import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical, Normal
from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange
from torch.cuda.amp import autocast

from sub_models.functions_losses import SymLogTwoHotLoss
from sub_models.attention_blocks import get_subsequent_mask_with_batch_length, get_subsequent_mask
from sub_models.transformer_model import StochasticTransformerKVCache
import agents


class EncoderBN(nn.Module):
    def __init__(self, in_channels, stem_channels, final_feature_width) -> None:
        super().__init__()

        backbone = []
        # stem
        backbone.append(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=stem_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            )
        )
        feature_width = 64//2
        channels = stem_channels
        backbone.append(nn.BatchNorm2d(stem_channels))
        backbone.append(nn.ReLU(inplace=True))

        # layers
        while True:
            backbone.append(
                nn.Conv2d(
                    in_channels=channels,
                    out_channels=channels*2,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False
                )
            )
            channels *= 2
            feature_width //= 2
            backbone.append(nn.BatchNorm2d(channels))
            backbone.append(nn.ReLU(inplace=True))

            if feature_width == final_feature_width:
                break

        self.backbone = nn.Sequential(*backbone)
        self.last_channels = channels

    def forward(self, x):
        batch_size = x.shape[0]
        x = rearrange(x, "B L C H W -> (B L) C H W")
        x = self.backbone(x)
        x = rearrange(x, "(B L) C H W -> B L (C H W)", B=batch_size)
        return x


class DecoderBN(nn.Module):
    def __init__(self, stoch_dim, last_channels, original_in_channels, stem_channels, final_feature_width) -> None:
        super().__init__()

        backbone = []
        # stem
        backbone.append(nn.Linear(stoch_dim, last_channels*final_feature_width*final_feature_width, bias=False))
        backbone.append(Rearrange('B L (C H W) -> (B L) C H W', C=last_channels, H=final_feature_width))
        backbone.append(nn.BatchNorm2d(last_channels))
        backbone.append(nn.ReLU(inplace=True))
        # residual_layer
        # backbone.append(ResidualStack(last_channels, 1, last_channels//4))
        # layers
        channels = last_channels
        feat_width = final_feature_width
        while True:
            if channels == stem_channels:
                break
            backbone.append(
                nn.ConvTranspose2d(
                    in_channels=channels,
                    out_channels=channels//2,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False
                )
            )
            channels //= 2
            feat_width *= 2
            backbone.append(nn.BatchNorm2d(channels))
            backbone.append(nn.ReLU(inplace=True))

        backbone.append(
            nn.ConvTranspose2d(
                in_channels=channels,
                out_channels=original_in_channels,
                kernel_size=4,
                stride=2,
                padding=1
            )
        )
        self.backbone = nn.Sequential(*backbone)

    def forward(self, sample):
        batch_size = sample.shape[0]
        obs_hat = self.backbone(sample)
        obs_hat = rearrange(obs_hat, "(B L) C H W -> B L C H W", B=batch_size)
        return obs_hat


class DistHead(nn.Module):
    '''
    Dist: abbreviation of distribution
    '''
    def __init__(self, image_feat_dim, transformer_hidden_dim, stoch_dim) -> None:
        super().__init__()
        self.stoch_dim = stoch_dim
        self.post_head = nn.Linear(image_feat_dim, stoch_dim*stoch_dim)
        self.prior_head = nn.Linear(transformer_hidden_dim, stoch_dim*stoch_dim)

    def unimix(self, logits, mixing_ratio=0.01):
        # uniform noise mixing
        probs = F.softmax(logits, dim=-1)
        mixed_probs = mixing_ratio * torch.ones_like(probs) / self.stoch_dim + (1-mixing_ratio) * probs
        logits = torch.log(mixed_probs)
        return logits

    def forward_post(self, x):
        logits = self.post_head(x)
        logits = rearrange(logits, "B L (K C) -> B L K C", K=self.stoch_dim)
        logits = self.unimix(logits)
        return logits

    def forward_prior(self, x):
        logits = self.prior_head(x)
        logits = rearrange(logits, "B L (K C) -> B L K C", K=self.stoch_dim)
        logits = self.unimix(logits)
        return logits


class RewardDecoder(nn.Module):
    def __init__(self, num_classes, embedding_size, transformer_hidden_dim) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(transformer_hidden_dim, transformer_hidden_dim, bias=False),
            nn.LayerNorm(transformer_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(transformer_hidden_dim, transformer_hidden_dim, bias=False),
            nn.LayerNorm(transformer_hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(transformer_hidden_dim, num_classes)

    def forward(self, feat):
        feat = self.backbone(feat)
        reward = self.head(feat)
        return reward


class TerminationDecoder(nn.Module):
    def __init__(self,  embedding_size, transformer_hidden_dim) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(transformer_hidden_dim, transformer_hidden_dim, bias=False),
            nn.LayerNorm(transformer_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(transformer_hidden_dim, transformer_hidden_dim, bias=False),
            nn.LayerNorm(transformer_hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(transformer_hidden_dim, 1),
            # nn.Sigmoid()
        )

    def forward(self, feat):
        feat = self.backbone(feat)
        termination = self.head(feat)
        termination = termination.squeeze(-1)  # remove last 1 dim
        return termination


class MSELoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, obs_hat, obs):
        loss = (obs_hat - obs)**2
        loss = reduce(loss, "B L C H W -> B L", "sum")
        return loss.mean()


class CategoricalKLDivLossWithFreeBits(nn.Module):
    def __init__(self, free_bits) -> None:
        super().__init__()
        self.free_bits = free_bits

    def forward(self, p_logits, q_logits):
        p_dist = OneHotCategorical(logits=p_logits)
        q_dist = OneHotCategorical(logits=q_logits)
        kl_div = torch.distributions.kl.kl_divergence(p_dist, q_dist)
        kl_div = reduce(kl_div, "B L D -> B L", "sum")
        kl_div = kl_div.mean()
        real_kl_div = kl_div
        kl_div = torch.max(torch.ones_like(kl_div)*self.free_bits, kl_div)
        return kl_div, real_kl_div


class CudaGraphFallback(RuntimeError):
    """A compiled imagination step would leave CUDA graphs (see fail_on_cudagraph_fallback)."""


def fail_on_cudagraph_fallback():
    """Make torch's CUDA graph trees raise instead of quietly running without CUDA graphs.

    Two cases: a graph that must be recorded again because an input it treats as fixed in memory
    moved (unexpected re-recording; each recording holds device memory, so repeated ones grow it
    without bound), and a graph skipped altogether (e.g. an input mutation it cannot manage).
    torch would log a hint and carry on, eagerly or with ever more recordings; this raises
    CudaGraphFallback with torch's reason instead, so the run stops where it can be diagnosed.
    Patches torch internals (checked: torch 2.12), and fails loudly if they have moved.
    """
    from torch._inductor import cudagraph_trees as trees
    manager = trees.CUDAGraphTreeManager
    if not hasattr(manager, "exceed_rerecord_limit") or not hasattr(trees, "log_cudagraph_skip_and_bump_counter"):
        raise CudaGraphFallback("torch's CUDA graph trees changed: the fallback guard needs updating")
    if getattr(manager, "_fail_on_fallback", False):
        return

    def exceed_rerecord_limit(self, node_id, function_id):   # any unexpected re-recording
        return self.num_rerecord[node_id][function_id] > 0

    def fail(msg):
        raise CudaGraphFallback(f"CUDA graphs would be skipped or re-recorded: {msg}")

    manager.exceed_rerecord_limit = exceed_rerecord_limit
    trees.log_cudagraph_skip_and_bump_counter = fail
    manager._fail_on_fallback = True


class WorldModel(nn.Module):
    def __init__(self, in_channels, action_dim,
                 transformer_max_length, transformer_hidden_dim, transformer_num_layers, transformer_num_heads,
                 action_kind="discrete"):
        super().__init__()
        self.transformer_hidden_dim = transformer_hidden_dim
        # "discrete" (integer actions, one-hot into the transformer) or "continuous"
        # (float vectors of size action_dim); see sub_models.transformer_model.encode_action.
        self.action_kind = action_kind
        self.action_dim = action_dim
        self.final_feature_width = 4
        self.stoch_dim = 32
        self.stoch_flattened_dim = self.stoch_dim*self.stoch_dim
        self.use_amp = True
        self.tensor_dtype = torch.bfloat16 if self.use_amp else torch.float32
        # What the model consumes from a posterior or prior wherever it would draw a sample
        # (transformer input, decoder input, agent input, imagination): "sample" = STORM's
        # straight-through one-hot sample; "probs" = the class probabilities themselves.
        self.latent_input = "sample"
        # Encoder-routed memories (set by the memory builder): before every transformer
        # call, hand each routed memory the encoder embedding of every token's frame --
        # the observed frame where there is one, else the frame decoded from the token.
        self.memory_routing = False
        self.memory_route_kind = "frame"     # "frame" | "context" (see route_from_embedding)
        self.memory_route_window = 16
        self._obs_route = None
        self._rollout_context = None
        # Routes a caller already has for the next observed tokens (B, L, D), e.g. episode
        # contexts stored with the replay buffer; used instead of route_from_embedding.
        self.route_override = None
        self.imagine_batch_size = -1
        self.imagine_batch_length = -1
        # torch.compile options for the imagined steps (None: eager), e.g. {"mode":
        # "reduce-overhead"}: CUDA graphs, which replay a step's many small kernels as one launch.
        self.compile_imagination = None
        self._compiled_step = None

        # Baseline method: EWC (Elastic Weight Consolidation)
        # Initialise EWC-related attributes.
        self.ewc = None
        self.ewc_enabled = False
        # Baseline method: PackNet
        self.packnet = None
        self.packnet_enabled = False

        self.encoder = EncoderBN(
            in_channels=in_channels,
            stem_channels=32,
            final_feature_width=self.final_feature_width
        )
        self.storm_transformer = StochasticTransformerKVCache(
            stoch_dim=self.stoch_flattened_dim,
            action_dim=action_dim,
            feat_dim=transformer_hidden_dim,
            num_layers=transformer_num_layers,
            num_heads=transformer_num_heads,
            max_length=transformer_max_length,
            dropout=0.1,
            action_kind=action_kind,
        )
        self.dist_head = DistHead(
            image_feat_dim=self.encoder.last_channels*self.final_feature_width*self.final_feature_width,
            transformer_hidden_dim=transformer_hidden_dim,
            stoch_dim=self.stoch_dim
        )
        self.image_decoder = DecoderBN(
            stoch_dim=self.stoch_flattened_dim,
            last_channels=self.encoder.last_channels,
            original_in_channels=in_channels,
            stem_channels=32,
            final_feature_width=self.final_feature_width
        )
        self.reward_decoder = RewardDecoder(
            num_classes=255,
            embedding_size=self.stoch_flattened_dim,
            transformer_hidden_dim=transformer_hidden_dim
        )
        self.termination_decoder = TerminationDecoder(
            embedding_size=self.stoch_flattened_dim,
            transformer_hidden_dim=transformer_hidden_dim
        )

        self.mse_loss_func = MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_with_logits_loss_func = nn.BCEWithLogitsLoss()
        self.symlog_twohot_loss_func = SymLogTwoHotLoss(num_classes=255, lower_bound=-20, upper_bound=20)
        self.categorical_kl_div_loss = CategoricalKLDivLossWithFreeBits(free_bits=1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def _routed_memories(self):
        if not hasattr(self, "_routed"):
            self._routed = [m for m in self.modules() if getattr(m, "route_dim", None) is not None]
        return self._routed

    def _routing_live(self):
        return getattr(self, "memory_routing", False) and any(m.active for m in self._routed_memories())

    def set_memory_route(self, route):
        """Hand every routed memory its route for the next transformer call (None clears it)."""
        for m in self._routed_memories():
            m.route = route

    def hold_memory_plan(self, hold):
        """While held, the routed memories route once, at their next call, and reuse that for every
        later call; only for calls whose tokens keep the same route. Either way the last one is dropped."""
        for m in self._routed_memories():
            m.hold_plan, m.plan = hold, None

    @torch.no_grad()
    def frame_route(self, flattened_sample):
        """The route of tokens with no observed frame: the encoder embedding of the decoded frame."""
        return self.encoder(self.image_decoder(flattened_sample).clamp(0, 1)).detach()

    @torch.no_grad()
    def route_from_embedding(self, embedding):
        """Routes of observed tokens (B, L, D): the frame embedding itself ("frame"), or the
        causal mean of the last ``memory_route_window`` frame embeddings ("context")."""
        if getattr(self, "memory_route_kind", "frame") == "frame":
            return embedding.detach()
        x = embedding.detach().float()
        c = torch.cat([torch.zeros_like(x[:, :1]), x.cumsum(1)], dim=1)
        t = torch.arange(1, x.shape[1] + 1, device=x.device)
        lo = (t - self.memory_route_window).clamp_min(0)
        return ((c[:, t] - c[:, lo]) / (t - lo).view(1, -1, 1).to(x.dtype)).to(embedding.dtype)

    def _observed_route(self, embedding):
        """Routes of observed tokens: the caller's override when it is aligned with them, else
        route_from_embedding."""
        ov = getattr(self, "route_override", None)
        if ov is not None:
            if ov.shape[:2] != embedding.shape[:2]:
                raise RuntimeError(f"route_override {tuple(ov.shape)} is not aligned with tokens "
                                   f"{tuple(embedding.shape[:2])}")
            return ov.detach().to(embedding.dtype)
        return self.route_from_embedding(embedding)

    def _unobserved_route(self, latent):
        """Routes of tokens with no observed frame of their own: the decoded frame's embedding
        ("frame"), or the context of the last observed frame, held fixed ("context")."""
        if getattr(self, "memory_route_kind", "frame") == "frame":
            return self.frame_route(latent)
        for ctx in (self._rollout_context, None if self._obs_route is None else self._obs_route[:, -1:]):
            if ctx is not None and ctx.shape[0] == latent.shape[0]:
                return ctx.expand(-1, latent.shape[1], -1)
        raise RuntimeError("context-routed memory: no observed context for these tokens")

    def encode_obs(self, obs):
        with torch.autocast(device_type=obs.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            embedding = self.encoder(obs)
            post_logits = self.dist_head.forward_post(embedding)
            sample = self.stright_throught_gradient(post_logits, sample_mode="random_sample")
            flattened_sample = self.flatten_sample(sample)
        self._obs_route = self._observed_route(embedding) if self._routing_live() else None
        return flattened_sample

    def calc_last_dist_feat(self, latent, action):
        with torch.autocast(device_type=latent.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            temporal_mask = get_subsequent_mask(latent)
            if self._routing_live():
                obs_route = self._obs_route
                aligned = obs_route is not None and obs_route.shape[:2] == latent.shape[:2]
                self.set_memory_route(obs_route if aligned else self._unobserved_route(latent))
            dist_feat = self.storm_transformer(latent, action, temporal_mask)
            last_dist_feat = dist_feat[:, -1:]
            if self._routing_live():   # a memory beside the prior head reads the last token only
                route = self._routed_memories()[0].route
                self.set_memory_route(route[:, -1:])
            prior_logits = self.dist_head.forward_prior(last_dist_feat)
            self.set_memory_route(None)
            prior_sample = self.stright_throught_gradient(prior_logits, sample_mode="random_sample")
            prior_flattened_sample = self.flatten_sample(prior_sample)
        return prior_flattened_sample, last_dist_feat

    def _next_step(self, latent, action, kv_cache_list):
        """One cached transformer step and its prior logits, without side effects."""
        with torch.autocast(device_type=latent.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            dist_feat, kv_cache_list = self.storm_transformer.step_with_kv_cache(latent, action, kv_cache_list)
            prior_logits = self.dist_head.forward_prior(dist_feat)   # a memory there reads the route too
        return dist_feat, prior_logits, kv_cache_list

    def _static_step(self, latent, action, kv_cache_list, position, routes, plans):
        """_next_step on a fixed-length cache (StochasticTransformerKVCache.step_with_static_cache).

        ``routes`` and ``plans``: each routed memory's route and held plan, passed in so that a
        compiled step takes them as inputs. Read from the modules instead, they would be static
        inputs of the CUDA graph, and every rollout's new ones would make it record again."""
        for m, route, plan in zip(self._routed_memories(), routes, plans):
            m.route, m.plan = route, plan
        with torch.autocast(device_type=latent.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            dist_feat, kv_cache_list = self.storm_transformer.step_with_static_cache(
                latent, action, kv_cache_list, position)
            prior_logits = self.dist_head.forward_prior(dist_feat)
        return dist_feat, prior_logits, kv_cache_list

    def _compiled_static_step(self):
        if self._compiled_step is None:
            import torch._dynamo
            # a recompilation per new shape (maps per memory read: 1, 2, 4, 8 or 16)
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            fail_on_cudagraph_fallback()
            torch._logging.set_logs(perf_hints=True)   # CUDA-graph warnings into the log
            self._compiled_step = torch.compile(self._static_step, **self.compile_imagination)
        return self._compiled_step

    def reset_compiled_imagination(self):
        """Drop the compiled imagination step and every CUDA graph, and free their memory
        (torch._dynamo.reset shuts torch's CUDA graph trees down): for when a memory table was
        replaced by a larger one, which a recorded graph would still read at its old address.
        The next rollout compiles and records again."""
        if self._compiled_step is None:
            return
        import gc
        import torch._dynamo
        self._compiled_step = None
        # The last rollout's attention cache is graph output, in the graphs' private memory pool:
        # holding it would keep that pool alive after the reset.
        self.storm_transformer.kv_cache_list = []
        for m in self._routed_memories():
            m.route, m.plan = None, None
        torch._dynamo.reset()        # shuts torch's CUDA graph trees down (their graphs and pools)
        gc.collect()                 # the trees' reference cycles
        if torch.cuda.is_available():
            torch.cuda.empty_cache() # back to the device, not kept by PyTorch's allocator

    def predict_next(self, last_flattened_sample, action, log_video=True, route=None, static_cache=None):
        """``static_cache``: ``(position, length)`` to run the step compiled, on a fixed-length
        cache (``compile_imagination``; only where every token's route is fixed: the imagined
        steps). ``position`` is the one-element tensor of the slot this step fills."""
        with torch.autocast(device_type=last_flattened_sample.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            if self._routing_live():
                self.set_memory_route(route if route is not None else self._unobserved_route(last_flattened_sample))
            transformer = self.storm_transformer
            if static_cache is None:
                dist_feat, prior_logits, transformer.kv_cache_list = self._next_step(
                    last_flattened_sample, action, transformer.kv_cache_list)
            else:
                position, length = static_cache
                if transformer.kv_cache_list[0].shape[1] < length:     # pad once, keep it fixed
                    transformer.kv_cache_list = [
                        F.pad(kv, (0, 0, 0, length - kv.shape[1])) for kv in transformer.kv_cache_list]
                memories = self._routed_memories()
                dist_feat, prior_logits, transformer.kv_cache_list = self._compiled_static_step()(
                    last_flattened_sample, action, transformer.kv_cache_list, position,
                    [m.route for m in memories], [m.plan for m in memories])
            self.set_memory_route(None)

            # decoding
            prior_sample = self.stright_throught_gradient(prior_logits, sample_mode="random_sample")
            prior_flattened_sample = self.flatten_sample(prior_sample)
            if log_video:
                obs_hat = self.image_decoder(prior_flattened_sample)
            else:
                obs_hat = None
            reward_hat = self.reward_decoder(dist_feat)
            reward_hat = self.symlog_twohot_loss_func.decode(reward_hat)
            termination_hat = self.termination_decoder(dist_feat)
            termination_hat = termination_hat > 0

        return obs_hat, reward_hat, termination_hat, prior_flattened_sample, dist_feat

    def stright_throught_gradient(self, logits, sample_mode="random_sample"):
        if sample_mode == "random_sample" and getattr(self, "latent_input", "sample") == "probs":
            sample_mode = "probs"   # see latent_input in __init__
        dist = OneHotCategorical(logits=logits)
        if sample_mode == "random_sample":
            sample = dist.sample() + dist.probs - dist.probs.detach()
        elif sample_mode == "mode":
            sample = dist.mode
        elif sample_mode == "probs":
            sample = dist.probs
        return sample

    def predict_next_backbone(self, latent, action):
        """Recorded-action evaluation without reward/termination decoder calls."""
        with torch.autocast(device_type=latent.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            if self._routing_live():
                self.set_memory_route(self._unobserved_route(latent))
            features = self.storm_transformer.forward_with_kv_cache(latent, action)
            logits = self.dist_head.forward_prior(features)
            self.set_memory_route(None)
            next_latent = self.flatten_sample(self.stright_throught_gradient(logits))
            image = self.image_decoder(next_latent)
        return image, next_latent

    def flatten_sample(self, sample):
        return rearrange(sample, "B L K C -> B L (K C)")

    def init_imagine_buffer(self, imagine_batch_size, imagine_batch_length, dtype, device):
        '''
        This can slightly improve the efficiency of imagine_data
        But may vary across different machines
        '''
        if self.imagine_batch_size != imagine_batch_size or self.imagine_batch_length != imagine_batch_length:
            print(f"init_imagine_buffer: {imagine_batch_size}x{imagine_batch_length}@{dtype}")
            self.imagine_batch_size = imagine_batch_size
            self.imagine_batch_length = imagine_batch_length
            latent_size = (imagine_batch_size, imagine_batch_length+1, self.stoch_flattened_dim)
            hidden_size = (imagine_batch_size, imagine_batch_length+1, self.transformer_hidden_dim)
            scalar_size = (imagine_batch_size, imagine_batch_length)
            action_size = scalar_size if self.action_kind == "discrete" else (*scalar_size, self.action_dim)
            self.latent_buffer = torch.zeros(latent_size, dtype=dtype, device=device)
            self.hidden_buffer = torch.zeros(hidden_size, dtype=dtype, device=device)
            # Continuous actions in float32: the actor scores these exact raw samples.
            action_dtype = dtype if self.action_kind == "discrete" else torch.float32
            self.action_buffer = torch.zeros(action_size, dtype=action_dtype, device=device)
            self.reward_hat_buffer = torch.zeros(scalar_size, dtype=dtype, device=device)
            self.termination_hat_buffer = torch.zeros(scalar_size, dtype=dtype, device=device)

    def imagine_data(self, agent: agents.ActorCriticAgent, sample_obs, sample_action,
                     imagine_batch_size, imagine_batch_length, log_video, logger, device="cuda",
                     step=None):
        self.init_imagine_buffer(imagine_batch_size, imagine_batch_length, dtype=self.tensor_dtype, device=device)
        obs_hat_list = []

        compiled = self.compile_imagination is not None
        if compiled and torch.cuda.is_available():
            torch.compiler.cudagraph_mark_step_begin()   # this rollout's graphs may reuse the last one's memory
        self.storm_transformer.reset_kv_cache_list(imagine_batch_size, dtype=self.tensor_dtype, device=device)
        # context
        context_latent = self.encode_obs(sample_obs)
        obs_route = self._obs_route
        for i in range(sample_obs.shape[1]):  # context_length is sample_obs.shape[1]
            if obs_route is not None and i == sample_obs.shape[1] - 1:
                # Imagined tokens keep this frame's context ("context" routes): route them once.
                self.hold_memory_plan(self.memory_route_kind == "context")
            last_obs_hat, last_reward_hat, last_termination_hat, last_latent, last_dist_feat = self.predict_next(
                context_latent[:, i:i+1],
                sample_action[:, i:i+1],
                log_video=log_video,
                route=None if obs_route is None else obs_route[:, i:i+1],
            )
        # Imagined tokens keep the context of the rollout's last observed frame.
        self._rollout_context = None if obs_route is None else obs_route[:, -1:]
        self.latent_buffer[:, 0:1] = last_latent
        self.hidden_buffer[:, 0:1] = last_dist_feat

        # imagine
        for i in range(imagine_batch_length):
            action = agent.sample(torch.cat([self.latent_buffer[:, i:i+1], self.hidden_buffer[:, i:i+1]], dim=-1))
            self.action_buffer[:, i:i+1] = action

            static = None
            if compiled:   # slot context + i of a cache as long as the whole rollout
                static = (torch.full((1,), sample_obs.shape[1] + i, dtype=torch.long, device=sample_obs.device),
                          sample_obs.shape[1] + imagine_batch_length)
            last_obs_hat, last_reward_hat, last_termination_hat, last_latent, last_dist_feat = self.predict_next(
                self.latent_buffer[:, i:i+1], self.action_buffer[:, i:i+1], log_video=log_video,
                static_cache=static)

            self.latent_buffer[:, i+1:i+2] = last_latent
            self.hidden_buffer[:, i+1:i+2] = last_dist_feat
            self.reward_hat_buffer[:, i:i+1] = last_reward_hat
            self.termination_hat_buffer[:, i:i+1] = last_termination_hat
            if log_video:
                obs_hat_list.append(last_obs_hat[::imagine_batch_size//16])  # uniform sample vec_env

        self._rollout_context = None
        self.hold_memory_plan(False)
        if log_video:
            logger.log("Imagine/predict_video", torch.clamp(torch.cat(obs_hat_list, dim=1), 0, 1).cpu().float().detach().numpy(), step=step)

        return torch.cat([self.latent_buffer, self.hidden_buffer], dim=-1), self.action_buffer, self.reward_hat_buffer, self.termination_hat_buffer

    def compute_loss(self, obs, action, reward, termination):
        """
        Compute the total STORM world model loss.
        Copy-pasted and made into a function from the original STORM implementation enabling calling from other functions.

        Args:
            obs: Observations tensor of shape (batch_size, batch_length, channels, height, width).
            action: Actions tensor of shape (batch_size, batch_length).
            reward: Rewards tensor of shape (batch_size, batch_length).
            termination: Termination flags tensor of shape (batch_size, batch_length).

        Returns:
            total_loss: The total loss combining reconstruction, reward, termination, dynamics, and representation losses.
            sample: The sampled latent representation from the posterior distribution.
            loss_dict: A dictionary containing individual loss components for logging purposes.
        """
        components, sample = self.compute_loss_components(obs, action, reward, termination)
        total_loss, loss_dict = self.combine_loss_components(components)
        return total_loss, sample, {name: value.item() for name, value in loss_dict.items()}

    def compute_loss_components(self, obs, action, reward=None, termination=None,
                                backbone=True, heads=True):
        """Differentiable losses, with genuinely optional decoder forwards.

        Historical ER batches request backbone=True, heads=False. Recent-head
        batches still backpropagate through posterior samples and the transformer.
        Raw KL means are returned before the free-bits floor for source pooling.
        """
        if not backbone and not heads:
            raise ValueError("At least one loss group must be requested")
        if heads and (reward is None or termination is None):
            raise ValueError("Head losses require reward and termination targets")
        batch_length = obs.shape[1]
        components = {}
        with torch.autocast(device_type=obs.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            # encoding
            embedding = self.encoder(obs)
            post_logits = self.dist_head.forward_post(embedding)
            sample = self.stright_throught_gradient(post_logits, sample_mode="random_sample")
            flattened_sample = self.flatten_sample(sample)

            # decoding image
            if backbone:
                obs_hat = self.image_decoder(flattened_sample)

            # transformer
            temporal_mask = get_subsequent_mask_with_batch_length(batch_length, flattened_sample.device)
            if self._routing_live():
                self.set_memory_route(self._observed_route(embedding))
            dist_feat = self.storm_transformer(flattened_sample, action, temporal_mask)
            if backbone:
                prior_logits = self.dist_head.forward_prior(dist_feat)
            self.set_memory_route(None)
            # decoding reward and termination with dist_feat
            if heads:
                reward_hat = self.reward_decoder(dist_feat)
                termination_hat = self.termination_decoder(dist_feat)

            # env loss
            if backbone:
                components["reconstruction_loss"] = self.mse_loss_func(obs_hat, obs)
                _, components["dynamics_real_kl_div"] = self.categorical_kl_div_loss(
                    post_logits[:, 1:].detach(), prior_logits[:, :-1])
                _, components["representation_real_kl_div"] = self.categorical_kl_div_loss(
                    post_logits[:, 1:], prior_logits[:, :-1].detach())
            if heads:
                components["reward_loss"] = self.symlog_twohot_loss_func(reward_hat, reward)
                components["termination_loss"] = self.bce_with_logits_loss_func(termination_hat, termination)

        return components, sample

    def combine_loss_components(self, components):
        """Apply STORM's coefficients and free bits after any source pooling."""
        losses = dict(components)
        free_bits = self.categorical_kl_div_loss.free_bits
        for name in ("dynamics", "representation"):
            raw = components[f"{name}_real_kl_div"]
            losses[f"{name}_loss"] = torch.maximum(torch.ones_like(raw) * free_bits, raw)
        total = (losses["reconstruction_loss"] + losses["reward_loss"]
                 + losses["termination_loss"] + 0.5 * losses["dynamics_loss"]
                 + 0.1 * losses["representation_loss"])
        return total, losses

    def compute_er_loss(self, recent_batch, replay_batch, mode):
        """One recent forward then one head-free replay forward in every mode."""
        if mode not in ("reservoir_fifo", "fifo_only", "reservoir_only"):
            raise ValueError(f"Unknown ER mode: {mode}")
        if recent_batch[0].shape[1] != replay_batch.obs.shape[1]:
            raise ValueError("ER recent and replay sequence lengths must match")
        recent, sample = self.compute_loss_components(
            *recent_batch, backbone=mode == "reservoir_fifo", heads=True)
        replay, _ = self.compute_loss_components(
            replay_batch.obs, replay_batch.action, backbone=True, heads=False)

        combined = dict(recent)
        weight = recent_batch[0].shape[0] / (recent_batch[0].shape[0] + replay_batch.obs.shape[0])
        for name in replay:
            combined[name] = (weight * recent[name] + (1 - weight) * replay[name]
                              if mode == "reservoir_fifo" else replay[name])
        total, losses = self.combine_loss_components(combined)
        # Detach only for diagnostics, after forming the differentiable objective.
        logs = {name: value.detach() for name, value in losses.items()}
        logs.update({f"er_recent/{name}": value.detach() for name, value in recent.items()})
        logs.update({f"er_replay/{name}": value.detach() for name, value in replay.items()})
        return total, sample, logs

    def update_er(self, recent_batch, replay_batch, mode, logger=None, step=None):
        if self.ewc_enabled or self.packnet_enabled:
            raise ValueError("ER cannot be combined with EWC or PackNet")
        self.train()
        total_loss, sample, loss_dict = self.compute_er_loss(recent_batch, replay_batch, mode)
        self._apply_update(total_loss, sample, loss_dict, logger, step)

    def update(self, obs, action, reward, termination, logger=None, step=None):
        self.train()

        # vanilla STORM loss compute
        total_loss, sample, loss_dict = self.compute_loss(obs, action, reward, termination)

        # Baseline method: EWC (Elastic Weight Consolidation)
        # If EWC is enabled, compute the EWC loss and add it to the total loss for regularisation
        if self.ewc_enabled and self.ewc is not None:
            ewc_loss = self.ewc.compute_ewc_loss()
            total_loss = total_loss + ewc_loss
            loss_dict["ewc_loss"] = ewc_loss.item()

        self._apply_update(total_loss, sample, loss_dict, logger, step)

    def _apply_update(self, total_loss, sample, loss_dict, logger=None, step=None):
        """Shared single optimiser/scaler step for ordinary STORM and ER."""
        # gradient descent
        self.scaler.scale(total_loss).backward()
        # bf16 memory tables have an optimizer of their own (lifelong_wm/sr_adam.py), stepped alongside;
        # none has a gradient before the first row is placed. The scaler checks only the main
        # optimizer's gradients for overflow, so a non-finite table gradient is handed to it as one
        # in a main gradient: the whole step is skipped and the scale backed off, as when the tables
        # were main parameters. (Unchecked, the scale doubles until the tables overflow, and the clip
        # below turns their NaN norm into NaN main gradients that the scaler already passed.)
        row_optimizer = getattr(self, "row_optimizer", None)
        row_grads = ([p.grad for g in row_optimizer.param_groups for p in g["params"] if p.grad is not None]
                     if row_optimizer is not None else [])
        row_finite = bool(torch.stack([torch.isfinite(g).all() for g in row_grads]).all()) if row_grads else False
        if row_grads and not row_finite and self.scaler.is_enabled():
            main_grad = next((p.grad for g in self.optimizer.param_groups for p in g["params"]
                              if p.grad is not None), None)
            if main_grad is not None:
                main_grad.fill_(float("inf"))
        self.scaler.unscale_(self.optimizer)  # for clip grad
        # The scaler's CUDA unscale kernel has no bf16 version, so the tables' gradients are unscaled
        # here (the scale is a power of two: exact).
        scaled = bool(row_grads) and self.scaler.is_enabled()
        if scaled:
            scale = self.scaler.get_scale()
            for g in row_grads:
                g.mul_(1.0 / scale)

        # Baseline method: PackNet
        if self.packnet_enabled and self.packnet is not None:
            self.packnet.mask_gradients() # Mask everything that is not part of the current task

        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1000.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # The tables step only when the scaler did: a backed-off scale means it skipped the step.
        if row_finite and (not scaled or self.scaler.get_scale() >= scale):
            row_optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if row_optimizer is not None:
            row_optimizer.zero_grad(set_to_none=True)

        if logger is not None:
            # Categorical latent utilisation: how many of the C categories the
            # posterior actually uses per group (collapse diagnostic). Computed
            # from the empirical frequencies of the sampled one-hot codes over
            # the batch; perplexity is the effective #categories used (out of
            # stoch_dim, 1 = collapsed), and usage is the same as normalised
            # entropy in [0, 1] (1 = uniform).
            with torch.no_grad():
                avg_probs = sample.detach().float().mean(dim=(0, 1))  # (K, C)
                num_categories = avg_probs.shape[-1]
                group_entropy = -(avg_probs * (avg_probs + 1e-8).log()).sum(dim=-1)
                categorical_perplexity = group_entropy.exp().mean()
                categorical_usage = (group_entropy / math.log(num_categories)).mean()
            logger.log("WorldModel/categorical_perplexity", categorical_perplexity.item(), step=step)
            logger.log("WorldModel/categorical_usage", categorical_usage.item(), step=step)
            logger.log("WorldModel/total_loss", total_loss.item(), step=step)
            for key, value in loss_dict.items():
                logger.log(f"WorldModel/{key}", value.item() if torch.is_tensor(value) else value, step=step)
