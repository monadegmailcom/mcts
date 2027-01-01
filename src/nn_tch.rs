//! libtorch backend (via `tch-rs`, cargo feature `tch`) for [`AlphaZeroNetConfig`] networks.
//!
//! Mirrors the candle implementation in [`crate::nn`] layer by layer **with identical parameter
//! names and shapes**, so `.safetensors` checkpoints are interchangeable between the backends.
//!
//! Thread model: one [`TchModel`] (VarStore + network) per device replica behind a `Mutex`. The
//! trainer and the inference worker share replica 0; training pauses the inference service, so
//! the lock is uncontended in practice. Apple MPS work is additionally serialized process-wide.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use tch::nn::{self, OptimizerConfig};
use tch::{Device, Kind, Tensor};

use crate::backend::NnDevice;
use crate::games::ncube::{CubeLayout, POSITION_FEATURES, SEQUENCE_FEATURES, SLOTTED_MOVES, move_sets};
use crate::nn::{AlphaZeroNetConfig, BlockLayout, POSITION_HIDDEN};
use crate::training::{HotBatch, StepPhase, StepTimes};

type Result<T> = candle_core::Result<T>;

fn err(e: tch::TchError) -> candle_core::Error {
    candle_core::Error::Msg(format!("libtorch: {e}"))
}

static MPS_LOCK: Mutex<()> = Mutex::new(());

fn mps_guard(dev: Device) -> Option<MutexGuard<'static, ()>> {
    (dev == Device::Mps).then(|| MPS_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Maps a backend-neutral device to a libtorch device (`gpu` = CUDA device `i`, else Apple MPS).
pub fn tch_device(dev: NnDevice) -> Device {
    match dev.gpu {
        None => Device::Cpu,
        Some(i) if tch::Cuda::is_available() => Device::Cuda(i),
        Some(_) => Device::Mps,
    }
}

/// Number of GPUs libtorch can use (CUDA devices, or 1 for Apple MPS).
pub fn gpu_count() -> usize {
    if tch::Cuda::is_available() {
        tch::Cuda::device_count() as usize
    } else if tch::utils::has_mps() {
        1
    } else {
        0
    }
}

pub fn gpu_name() -> Option<String> {
    if tch::Cuda::is_available() {
        Some(format!("{} × CUDA", tch::Cuda::device_count()))
    } else if tch::utils::has_mps() {
        Some("MPS".to_string())
    } else {
        None
    }
}

// ------------------------------------------------------------------------------------------------
// Layers (names match `crate::nn`)
// ------------------------------------------------------------------------------------------------

fn linear(p: nn::Path, i: usize, o: usize) -> nn::Linear {
    nn::linear(p, i as i64, o as i64, Default::default())
}

/// Final policy/value layer, zero-initialized like `crate::nn::linear_zero`.
/// The bias of the value head's last layer, by the end of its name in a [`nn::VarStore`].
const VALUE_BIAS: &str = "value_fc2.bias";

fn linear_zero(p: nn::Path, i: usize, o: usize) -> nn::Linear {
    let cfg = nn::LinearConfig {
        ws_init: nn::Init::Const(0.0),
        bs_init: Some(nn::Init::Const(0.0)),
        bias: true,
    };
    nn::linear(p, i as i64, o as i64, cfg)
}

fn layer_norm(p: nn::Path, d: usize) -> nn::LayerNorm {
    nn::layer_norm(p, vec![d as i64], nn::LayerNormConfig { eps: 1e-5, ..Default::default() })
}

fn conv(p: nn::Path, i: usize, o: usize, k: usize, bias: bool) -> nn::Conv2D {
    let cfg = nn::ConvConfig { padding: (k / 2) as i64, bias, ..Default::default() };
    nn::conv2d(p, i as i64, o as i64, k as i64, cfg)
}

/// `GroupNorm(1, C)` built from `layer_norm` over `(C, H, W)` plus a per-channel affine: same math
/// as candle's `group_norm(1, ..)`, and (unlike libtorch's fused group norm) it has a backward
/// pass on Apple MPS.
#[derive(Debug)]
struct GroupNorm1 {
    weight: Tensor,
    bias: Tensor,
}

impl GroupNorm1 {
    fn new(p: nn::Path, c: usize) -> Self {
        Self {
            weight: p.var("weight", &[c as i64], nn::Init::Const(1.0)),
            bias: p.var("bias", &[c as i64], nn::Init::Const(0.0)),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let s = x.size();
        let y = x.layer_norm(&s[1..], None::<Tensor>, None::<Tensor>, 1e-5, false);
        y * self.weight.view([1, s[1], 1, 1]) + self.bias.view([1, s[1], 1, 1])
    }
}

#[derive(Debug)]
struct MlpBlock {
    fc1: nn::Linear,
    norm1: nn::LayerNorm,
    fc2: nn::Linear,
    norm2: nn::LayerNorm,
}

impl MlpBlock {
    fn new(p: nn::Path, d: usize) -> Self {
        Self {
            fc1: linear(&p / "fc1", d, d),
            norm1: layer_norm(&p / "norm1", d),
            fc2: linear(&p / "fc2", d, d),
            norm2: layer_norm(&p / "norm2", d),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let h = x.apply(&self.fc1).apply(&self.norm1).relu();
        (x + h.apply(&self.fc2).apply(&self.norm2)).relu()
    }
}

#[derive(Debug)]
struct ConvBlock {
    conv1: nn::Conv2D,
    norm1: GroupNorm1,
    conv2: nn::Conv2D,
    norm2: GroupNorm1,
}

#[derive(Debug)]
enum Trunk {
    ResNet {
        shape: [i64; 3],
        init_conv: nn::Conv2D,
        init_norm: GroupNorm1,
        blocks: Vec<ConvBlock>,
        policy_conv: nn::Conv2D,
        policy_norm: GroupNorm1,
        policy_fc1: nn::Linear,
        policy_fc2: nn::Linear,
        value_conv: nn::Conv2D,
        value_norm: GroupNorm1,
        value_fc1: nn::Linear,
        value_fc2: nn::Linear,
    },
    ResMlp {
        input_fc: nn::Linear,
        input_norm: nn::LayerNorm,
        blocks: Vec<MlpBlock>,
        policy_fc1: nn::Linear,
        policy_fc2: nn::Linear,
        value_fc1: nn::Linear,
        value_fc2: nn::Linear,
    },
    Block {
        layout: BlockLayout,
        local_dim: usize,
        /// Policy contexts: 1 (shared by all blocks) or one per block.
        ctx_blocks: usize,
        local_fc1: nn::Linear,
        local_norm1: nn::LayerNorm,
        local_fc2: nn::Linear,
        local_norm2: nn::LayerNorm,
        global_fc: nn::Linear,
        global_norm: nn::LayerNorm,
        blocks: Vec<MlpBlock>,
        policy_ctx: nn::Linear,
        policy_fc1: nn::Linear,
        policy_fc2: nn::Linear,
        value_fc1: nn::Linear,
        value_fc2: nn::Linear,
    },
    Brick {
        /// The cube sizes this network evaluates; no other field depends on the size.
        cubes: Vec<BrickGeometry>,
        colors_fc: nn::Linear,
        position_fc: nn::Linear,
        brick_norm: nn::LayerNorm,
        filter_fc1: nn::Linear,
        filter_fc2: nn::Linear,
        input_fc: nn::Linear,
        input_norm: nn::LayerNorm,
        blocks: Vec<MlpBlock>,
        policy_fc1: nn::Linear,
        layer_fc1: nn::Linear,
        layer_fc2: nn::Linear,
        /// The output weights of a sequence that is a move, from the positions of its layer
        /// turns one after the other, as `layer_fc1` and `layer_fc2` give a turn's from its
        /// layer's: in a network made for a cube with room for such moves. The same weights
        /// serve every sequence, so a cube may be given others than it was trained with.
        sequence_fc: Option<(nn::Linear, nn::Linear)>,
        value_fc1: nn::Linear,
        value_fc2: nn::Linear,
    },
}

/// The output for which a cube has no move.
const NO_MOVE_LOGIT: f64 = -1e4;

/// A [`CubeLayout`] on the network's device.
#[derive(Debug)]
struct BrickGeometry {
    stickers: Tensor,
    brick_position: Tensor,
    layer_position: Tensor,
    moves: Tensor,
    /// `[sequences, SEQUENCE_FEATURES]`, if the cube has sequences as moves.
    sequence_position: Option<Tensor>,
    /// The outputs for which the cube has no move: room for sequences it was not given.
    spare: i64,
}

impl BrickGeometry {
    fn new(size: usize, moves: usize, device: Device) -> Self {
        let layout = CubeLayout::new(size, moves);
        let features = |x: &[f32]| Tensor::from_slice(x).view([-1, POSITION_FEATURES as i64]).to_device(device);
        let rows = (layout.sequence_position.len() / SEQUENCE_FEATURES) as i64;
        let sequences = Tensor::from_slice(&layout.sequence_position).view([rows, SEQUENCE_FEATURES as i64]);
        let spare = (moves - layout.moves.len()) as i64 - rows;
        Self {
            stickers: Tensor::from_slice(&layout.stickers).to_device(device),
            brick_position: features(&layout.brick_position),
            layer_position: features(&layout.layer_position),
            moves: Tensor::from_slice(&layout.moves).to_device(device),
            sequence_position: (rows > 0).then(|| sequences.to_device(device)),
            spare,
        }
    }

    /// Width of the network's input for this cube.
    fn inputs(&self) -> i64 {
        36 * (self.layer_position.size()[0] / 3).pow(2)
    }
}

/// libtorch policy-value network (`[B, G]` -> `([B, P] logits, [B, N] tanh values)`).
#[derive(Debug)]
pub struct TchNet {
    trunk: Trunk,
}

impl TchNet {
    pub fn new(p: &nn::Path, cfg: &AlphaZeroNetConfig, g: usize, pol: usize, n: usize) -> Self {
        let trunk = match *cfg {
            AlphaZeroNetConfig::ResNet2d {
                in_channels,
                board_height,
                board_width,
                channels,
                num_res_blocks,
                policy_channels,
                value_channels,
                fc_hidden,
            } => {
                assert_eq!(in_channels * board_height * board_width, g, "ResNet2d dimensions C*H*W must equal G");
                let area = board_height * board_width;
                Trunk::ResNet {
                    shape: [in_channels as i64, board_height as i64, board_width as i64],
                    init_conv: conv(p / "init_conv", in_channels, channels, 3, false),
                    init_norm: GroupNorm1::new(p / "init_norm", channels),
                    blocks: (0..num_res_blocks)
                        .map(|i| {
                            let b = p / format!("res_{i}");
                            ConvBlock {
                                conv1: conv(&b / "conv1", channels, channels, 3, false),
                                norm1: GroupNorm1::new(&b / "norm1", channels),
                                conv2: conv(&b / "conv2", channels, channels, 3, false),
                                norm2: GroupNorm1::new(&b / "norm2", channels),
                            }
                        })
                        .collect(),
                    policy_conv: conv(p / "policy_conv", channels, policy_channels, 1, true),
                    policy_norm: GroupNorm1::new(p / "policy_norm", policy_channels),
                    policy_fc1: linear(p / "policy_fc1", policy_channels * area, fc_hidden),
                    policy_fc2: linear_zero(p / "policy_fc2", fc_hidden, pol),
                    value_conv: conv(p / "value_conv", channels, value_channels, 1, true),
                    value_norm: GroupNorm1::new(p / "value_norm", value_channels),
                    value_fc1: linear(p / "value_fc1", value_channels * area, fc_hidden),
                    value_fc2: linear_zero(p / "value_fc2", fc_hidden, n),
                }
            }
            AlphaZeroNetConfig::ResMlp { hidden_dim, num_res_blocks, head_hidden } => Trunk::ResMlp {
                input_fc: linear(p / "input_fc", g, hidden_dim),
                input_norm: layer_norm(p / "input_norm", hidden_dim),
                blocks: (0..num_res_blocks).map(|i| MlpBlock::new(p / format!("res_{i}"), hidden_dim)).collect(),
                policy_fc1: linear(p / "policy_fc1", hidden_dim, head_hidden),
                policy_fc2: linear_zero(p / "policy_fc2", head_hidden, pol),
                value_fc1: linear(p / "value_fc1", hidden_dim, head_hidden),
                value_fc2: linear_zero(p / "value_fc2", head_hidden, n),
            },
            AlphaZeroNetConfig::BlockNet {
                in_planes,
                board_height,
                board_width,
                block_height,
                block_width,
                local_dim,
                hidden_dim,
                num_res_blocks,
                head_hidden,
                per_block_context,
            } => {
                let layout = BlockLayout {
                    planes: in_planes,
                    rows: board_height / block_height,
                    cols: board_width / block_width,
                    bh: block_height,
                    bw: block_width,
                };
                assert_eq!(in_planes * board_height * board_width, g, "BlockNet requires G == in_planes * H * W");
                assert_eq!(board_height * board_width, pol, "BlockNet requires P == H * W");
                let (tokens, cells) = (layout.num_blocks(), layout.cells());
                let ctx_blocks = if per_block_context { tokens } else { 1 };
                Trunk::Block {
                    layout,
                    local_dim,
                    ctx_blocks,
                    local_fc1: linear(p / "local_fc1", in_planes * cells, local_dim),
                    local_norm1: layer_norm(p / "local_norm1", local_dim),
                    local_fc2: linear(p / "local_fc2", local_dim, local_dim),
                    local_norm2: layer_norm(p / "local_norm2", local_dim),
                    global_fc: linear(p / "global_fc", tokens * local_dim, hidden_dim),
                    global_norm: layer_norm(p / "global_norm", hidden_dim),
                    blocks: (0..num_res_blocks).map(|i| MlpBlock::new(p / format!("res_{i}"), hidden_dim)).collect(),
                    policy_ctx: linear(p / "policy_ctx", hidden_dim, ctx_blocks * local_dim),
                    policy_fc1: linear(p / "policy_fc1", local_dim, head_hidden),
                    policy_fc2: linear_zero(p / "policy_fc2", head_hidden, cells),
                    value_fc1: linear(p / "value_fc1", hidden_dim, head_hidden),
                    value_fc2: linear_zero(p / "value_fc2", head_hidden, n),
                }
            }
            AlphaZeroNetConfig::BrickNet { size, brick_dim, filters, hidden_dim, num_res_blocks, head_hidden } => {
                assert_eq!((36 * size * size, true), (g, move_sets(size).contains(&pol)), "BrickNet requires a cube's G and P");
                let cube = BrickGeometry::new(size, pol, p.device());
                let sequence_fc = (pol == SLOTTED_MOVES).then(|| {
                    let fc1 = linear(p / "sequence_fc1", SEQUENCE_FEATURES, POSITION_HIDDEN);
                    (fc1, linear_zero(p / "sequence_fc2", POSITION_HIDDEN, head_hidden))
                });
                Trunk::Brick {
                    cubes: vec![cube],
                    sequence_fc,
                    colors_fc: linear(p / "colors_fc", 36, brick_dim),
                    position_fc: linear(p / "position_fc", POSITION_FEATURES, brick_dim),
                    brick_norm: layer_norm(p / "brick_norm", brick_dim),
                    filter_fc1: linear(p / "filter_fc1", POSITION_FEATURES, POSITION_HIDDEN),
                    filter_fc2: linear(p / "filter_fc2", POSITION_HIDDEN, filters),
                    input_fc: linear(p / "input_fc", filters * brick_dim, hidden_dim),
                    input_norm: layer_norm(p / "input_norm", hidden_dim),
                    blocks: (0..num_res_blocks).map(|i| MlpBlock::new(p / format!("res_{i}"), hidden_dim)).collect(),
                    policy_fc1: linear(p / "policy_fc1", hidden_dim, head_hidden),
                    layer_fc1: linear(p / "layer_fc1", POSITION_FEATURES, POSITION_HIDDEN),
                    layer_fc2: linear_zero(p / "layer_fc2", POSITION_HIDDEN, 2 * head_hidden),
                    value_fc1: linear(p / "value_fc1", hidden_dim, head_hidden),
                    value_fc2: linear_zero(p / "value_fc2", head_hidden, n),
                }
            }
        };
        Self { trunk }
    }

    /// Makes a [`AlphaZeroNetConfig::BrickNet`] evaluate cubes of another `size` too, with `moves`
    /// moves, told apart by the input's width. Returns whether the network can.
    pub fn add_cube(&mut self, size: usize, moves: usize) -> bool {
        let Trunk::Brick { cubes, colors_fc, .. } = &mut self.trunk else { return false };
        cubes.push(BrickGeometry::new(size, moves, colors_fc.ws.device()));
        true
    }

    pub fn forward(&self, xs: &Tensor) -> (Tensor, Tensor) {
        let b = xs.size()[0];
        match &self.trunk {
            Trunk::ResNet {
                shape,
                init_conv,
                init_norm,
                blocks,
                policy_conv,
                policy_norm,
                policy_fc1,
                policy_fc2,
                value_conv,
                value_norm,
                value_fc1,
                value_fc2,
            } => {
                let x = xs.view([b, shape[0], shape[1], shape[2]]);
                let mut h = init_norm.forward(&x.apply(init_conv)).relu();
                for blk in blocks {
                    let t = blk.norm1.forward(&h.apply(&blk.conv1)).relu();
                    h = (&h + blk.norm2.forward(&t.apply(&blk.conv2))).relu();
                }
                let p = policy_norm.forward(&h.apply(policy_conv)).relu().flatten(1, -1);
                let v = value_norm.forward(&h.apply(value_conv)).relu().flatten(1, -1);
                (p.apply(policy_fc1).relu().apply(policy_fc2), v.apply(value_fc1).relu().apply(value_fc2).tanh())
            }
            Trunk::ResMlp { input_fc, input_norm, blocks, policy_fc1, policy_fc2, value_fc1, value_fc2 } => {
                let mut h = xs.apply(input_fc).apply(input_norm).relu();
                for blk in blocks {
                    h = blk.forward(&h);
                }
                (h.apply(policy_fc1).relu().apply(policy_fc2), h.apply(value_fc1).relu().apply(value_fc2).tanh())
            }
            Trunk::Block {
                layout: l,
                local_dim,
                ctx_blocks,
                local_fc1,
                local_norm1,
                local_fc2,
                local_norm2,
                global_fc,
                global_norm,
                blocks,
                policy_ctx,
                policy_fc1,
                policy_fc2,
                value_fc1,
                value_fc2,
            } => {
                let (planes, rows, cols, bh, bw) = (l.planes as i64, l.rows as i64, l.cols as i64, l.bh as i64, l.bw as i64);
                let tokens = xs
                    .view([b, planes, rows, bh, cols, bw])
                    .permute([0, 2, 4, 1, 3, 5])
                    .reshape([b, rows * cols, planes * bh * bw]);
                let t = tokens.apply(local_fc1).apply(local_norm1).relu();
                let t = (&t + t.apply(local_fc2).apply(local_norm2)).relu();
                let mut g = t.reshape([b, rows * cols * *local_dim as i64]).apply(global_fc).apply(global_norm).relu();
                for blk in blocks {
                    g = blk.forward(&g);
                }
                let pt = (&t + g.apply(policy_ctx).view([b, *ctx_blocks as i64, *local_dim as i64])).relu();
                let logits = pt
                    .apply(policy_fc1)
                    .relu()
                    .apply(policy_fc2)
                    .view([b, rows, cols, bh, bw])
                    .permute([0, 1, 3, 2, 4])
                    .reshape([b, rows * bh * cols * bw]);
                (logits, g.apply(value_fc1).relu().apply(value_fc2).tanh())
            }
            Trunk::Brick {
                cubes,
                colors_fc,
                position_fc,
                brick_norm,
                filter_fc1,
                filter_fc2,
                input_fc,
                input_norm,
                blocks,
                policy_fc1,
                layer_fc1,
                layer_fc2,
                sequence_fc,
                value_fc1,
                value_fc2,
            } => {
                let cube = cubes.iter().find(|c| c.inputs() == xs.size()[1]).expect("no cube of this input's size was added");
                let BrickGeometry { stickers, brick_position, layer_position, moves, sequence_position, spare } = cube;
                let bricks = brick_position.size()[0];
                // A blank sticker at the end stands for the sides on which a brick has none.
                let blank = Tensor::zeros([b, 1, 6], (xs.kind(), xs.device()));
                let colors = Tensor::cat(&[&xs.view([b, -1, 6]), &blank], 1).index_select(1, stickers).view([b, bricks, 36]);
                let t = (colors.apply(colors_fc) + brick_position.apply(position_fc)).apply(brick_norm).relu();
                let filters = brick_position.apply(filter_fc1).relu().apply(filter_fc2).transpose(0, 1) / (bricks as f64).sqrt();
                let mut h = filters.matmul(&t).flatten(1, -1).apply(input_fc).apply(input_norm).relu();
                for blk in blocks {
                    h = blk.forward(&h);
                }
                let head = h.apply(policy_fc1).relu();
                let weights = layer_position.apply(layer_fc1).relu().apply(layer_fc2).view([-1, head.size()[1]]);
                let mut logits = vec![head.matmul(&weights.transpose(0, 1)).index_select(1, moves)];
                if let Some(positions) = sequence_position {
                    let (fc1, fc2) = sequence_fc.as_ref().expect("a network made for a cube with sequences as moves");
                    let weights = positions.apply(fc1).relu().apply(fc2);
                    logits.push(head.matmul(&weights.transpose(0, 1)));
                }
                if *spare > 0 {
                    // No move, no probability: the loss and a search leave these outputs alone.
                    logits.push(Tensor::full([b, *spare], NO_MOVE_LOGIT, (head.kind(), head.device())));
                }
                (Tensor::cat(&logits, 1), h.apply(value_fc1).relu().apply(value_fc2).tanh())
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Model replicas, evaluator and trainer
// ------------------------------------------------------------------------------------------------

/// A batch of training positions on the device.
struct DeviceBatch {
    inputs: Tensor,
    policies: Policies,
    values: Tensor,
    positions: usize,
}

/// The policy targets of a batch: per position a weight for every move, or the one move that has
/// all the weight.
enum Policies {
    Spread(Tensor),
    Moves(Tensor),
}

/// The mean `(total, policy, value)` losses of steps that left theirs on the device
/// ([`TchTrainer::train_step_hot`]): waits for the device to finish them.
pub fn mean_losses(steps: &[&Tensor]) -> [f32; 3] {
    let _mps = steps.first().and_then(|losses| mps_guard(losses.device()));
    let mut mean = [0f32; 3];
    Tensor::stack(steps, 0).mean_dim(0, false, Kind::Float).to_device(Device::Cpu).copy_data(&mut mean, 3);
    mean
}

/// Times the phases of a training step, if it has `times` to add them to.
struct PhaseClock<'a> {
    times: Option<&'a mut StepTimes>,
    device: Device,
    since: Instant,
}

impl PhaseClock<'_> {
    /// Ends `phase`: its calls took until now, and a CUDA device is waited for until it has done
    /// what they handed it, so that this work counts for the phase and not for a later one.
    fn lap(&mut self, phase: StepPhase) {
        let Some(times) = &mut self.times else { return };
        let calls = self.since.elapsed();
        if let Device::Cuda(index) = self.device {
            tch::Cuda::synchronize(index as i64);
        }
        times.add(phase, calls, self.since.elapsed() - calls);
        self.since = Instant::now();
    }
}

/// One network replica on one device.
pub struct TchModel {
    pub vs: nn::VarStore,
    pub net: TchNet,
    pub device: Device,
}

impl TchModel {
    pub fn new(cfg: &AlphaZeroNetConfig, device: Device, g: usize, p: usize, n: usize) -> Self {
        let _mps = mps_guard(device);
        let vs = nn::VarStore::new(device);
        let net = TchNet::new(&vs.root(), cfg, g, p, n);
        Self { vs, net, device }
    }
}

pub type SharedModel = Arc<Mutex<TchModel>>;

fn lock(m: &SharedModel) -> MutexGuard<'_, TchModel> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Multi-replica libtorch evaluator: inference worker `i` uses replica `i % replicas`, and
/// [`TchEvaluator::sync_workers`] refreshes the replicas from `master`. A standalone evaluator
/// evaluates on its master; one built for a trainer ([`TchEvaluator::new`]) holds copies only, so
/// the trainer can update its weights while inference runs. Clones share weights.
#[derive(Clone)]
pub struct TchEvaluator {
    master: SharedModel,
    replicas: Vec<SharedModel>,
    cfg: AlphaZeroNetConfig,
    dims: (usize, usize, usize),
}

impl TchEvaluator {
    /// Replicas on `devices` with copies of the trainer's `master` weights.
    pub fn new(master: SharedModel, cfg: AlphaZeroNetConfig, devices: &[NnDevice], dims: (usize, usize, usize)) -> Result<Self> {
        let replicas = devices.iter().map(|&d| Self::replica(&cfg, d, dims)).collect();
        Self::with_replicas(master, replicas, cfg, dims)
    }

    pub fn standalone(cfg: &AlphaZeroNetConfig, devices: &[NnDevice], dims: (usize, usize, usize), checkpoint: Option<&Path>) -> Result<Self> {
        let dev = tch_device(devices.first().copied().unwrap_or(NnDevice::CPU_TCH));
        let mut model = TchModel::new(cfg, dev, dims.0, dims.1, dims.2);
        if let Some(path) = checkpoint {
            let _mps = mps_guard(dev);
            model.vs.load(path).map_err(err)?;
        }
        let master = Arc::new(Mutex::new(model));
        let replicas = std::iter::once(Arc::clone(&master))
            .chain(devices.iter().skip(1).map(|&d| Self::replica(cfg, d, dims)))
            .collect();
        Self::with_replicas(master, replicas, *cfg, dims)
    }

    fn replica(cfg: &AlphaZeroNetConfig, device: NnDevice, dims: (usize, usize, usize)) -> SharedModel {
        Arc::new(Mutex::new(TchModel::new(cfg, tch_device(device), dims.0, dims.1, dims.2)))
    }

    fn with_replicas(master: SharedModel, replicas: Vec<SharedModel>, cfg: AlphaZeroNetConfig, dims: (usize, usize, usize)) -> Result<Self> {
        let eval = Self { master, replicas, cfg, dims };
        eval.sync_workers()?;
        Ok(eval)
    }

    pub fn num_replicas(&self) -> usize {
        self.replicas.len()
    }

    /// Copies the master's weights into every replica that is not the master itself. A replica
    /// is locked only while it is copied, so inference on the others goes on.
    pub fn sync_workers(&self) -> Result<()> {
        let master = lock(&self.master);
        for replica in self.replicas.iter().filter(|r| !Arc::ptr_eq(r, &self.master)) {
            // Lock order: master, replica, then the MPS lock (as in `evaluate_flat`).
            let mut replica = lock(replica);
            let _mps = mps_guard(replica.device);
            replica.vs.copy(&master.vs).map_err(err)?;
        }
        Ok(())
    }

    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        let m = lock(&self.master);
        let _mps = mps_guard(m.device);
        m.vs.save(path).map_err(err)
    }

    pub fn load_safetensors(&self, path: &Path) -> Result<()> {
        {
            let mut m = lock(&self.master);
            let _mps = mps_guard(m.device);
            m.vs.load(path).map_err(err)?;
        }
        self.sync_workers()
    }

    pub fn reset_random_weights(&self) -> Result<()> {
        {
            let mut m = lock(&self.master);
            let fresh = TchModel::new(&self.cfg, m.device, self.dims.0, self.dims.1, self.dims.2);
            let _mps = mps_guard(m.device);
            m.vs.copy(&fresh.vs).map_err(err)?;
        }
        self.sync_workers()
    }

    /// Writes raw policy logits and values for `b` flat states (`states.len() == b * G`).
    pub fn evaluate_flat(&self, worker_id: usize, states: &[f32], b: usize, out_p: &mut [f32], out_v: &mut [f32]) {
        let (g, p, n) = self.dims;
        // Host-side copies happen outside the locks, so other users of this replica (or of the
        // GPU) are only blocked while the device works.
        let x = Tensor::from_slice(states).view([b as i64, g as i64]);
        let (logits, v) = {
            let m = lock(&self.replicas[worker_id % self.replicas.len()]);
            let _mps = mps_guard(m.device);
            let _ng = tch::no_grad_guard();
            let (logits, v) = m.net.forward(&x.to_device(m.device));
            // Device tensors are dropped before the guards (reverse declaration order).
            (logits.to_device(Device::Cpu), v.to_device(Device::Cpu))
        };
        logits.copy_data(out_p, b * p);
        v.copy_data(out_v, b * n);
    }
}

/// AdamW trainer over its model (the master of [`TchEvaluator::new`]), plus the exponentially
/// weighted average (EWA) of its weights in a second model.
pub struct TchTrainer {
    model: SharedModel,
    opt: nn::Optimizer,
    ewa: Box<TchModel>,
    cfg: AlphaZeroNetConfig,
}

impl TchTrainer {
    pub fn new(cfg: AlphaZeroNetConfig, lr: f64, wd: f64, device: NnDevice, dims: (usize, usize, usize)) -> Result<Self> {
        let model = TchModel::new(&cfg, tch_device(device), dims.0, dims.1, dims.2);
        let opt = Self::optimizer(&model.vs, lr, wd)?;
        let ewa = Box::new(TchModel::new(&cfg, model.device, dims.0, dims.1, dims.2));
        let mut trainer = Self { model: Arc::new(Mutex::new(model)), opt, ewa, cfg };
        trainer.reset_ewa()?;
        Ok(trainer)
    }

    /// See [`TchNet::add_cube`].
    pub fn add_cube(&mut self, size: usize, moves: usize) -> bool {
        let mut m = lock(&self.model);
        let _mps = mps_guard(m.device);
        m.net.add_cube(size, moves) && self.ewa.net.add_cube(size, moves)
    }

    /// Restarts the average at the current weights (after loading or resetting them).
    fn reset_ewa(&mut self) -> Result<()> {
        let m = lock(&self.model);
        let _mps = mps_guard(m.device);
        self.ewa.vs.copy(&m.vs).map_err(err)
    }

    /// Policy cross-entropy, value MSE and their sum of `net` on a batch.
    fn losses(net: &TchNet, batch: &DeviceBatch) -> [Tensor; 3] {
        let (logits, v) = net.forward(&batch.inputs);
        let log_p = logits.log_softmax(1, Kind::Float);
        let of_targets = match &batch.policies {
            Policies::Spread(pi) => (pi * log_p).sum(Kind::Float),
            Policies::Moves(moves) => log_p.gather(1, moves, false).sum(Kind::Float),
        };
        let policy_loss = -of_targets / batch.positions as f64;
        // Over the known targets: a NaN target means "no value label" (see the candle trainer).
        let z = &batch.values;
        let known = z.isnan().logical_not();
        let filled = z.where_self(&known, &v.detach());
        let value_loss = (&v - filled).square().sum(Kind::Float) / known.sum(Kind::Float).clamp_min(1.0);
        [&policy_loss + &value_loss, policy_loss, value_loss]
    }

    fn batch(dev: Device, states: &[f32], policies: &[f32], values: &[f32], b: usize) -> DeviceBatch {
        let [inputs, policies, values] =
            [states, policies, values].map(|data| Tensor::from_slice(data).view([b as i64, -1]).to_device(dev));
        DeviceBatch { inputs, policies: Policies::Spread(policies), values, positions: b }
    }

    /// `batch` on the device, its inputs spelled out there: a 1 where a group's class is the
    /// input's.
    fn hot_batch(dev: Device, batch: &HotBatch) -> DeviceBatch {
        let b = batch.positions() as i64;
        let classes = Tensor::arange(batch.classes as i64, (Kind::Uint8, dev));
        let groups = Tensor::from_slice(&batch.inputs).to_device(dev).unsqueeze(-1);
        let inputs = groups.eq_tensor(&classes).to_kind(Kind::Float).view([b, -1]);
        let moves = Tensor::from_slice(&batch.moves).to_device(dev).unsqueeze(-1);
        let values = Tensor::from_slice(&batch.values).view([b, -1]).to_device(dev);
        DeviceBatch { inputs, policies: Policies::Moves(moves), values, positions: batch.positions() }
    }

    /// Forward, backward and AdamW step on `batch`, then the EWA update with factor `average`, if
    /// the average takes in this step's weights; returns the `(total, policy, value)` losses on
    /// the device.
    fn step(&mut self, batch: &DeviceBatch, average: Option<f64>, clock: &mut PhaseClock) -> [Tensor; 3] {
        let m = lock(&self.model);
        let losses = Self::losses(&m.net, batch);
        clock.lap(StepPhase::Forward);
        self.opt.zero_grad();
        losses[0].backward();
        clock.lap(StepPhase::Backward);
        self.opt.step();
        clock.lap(StepPhase::Optimizer);
        if let Some(decay) = average {
            // `ewa = decay * ewa + (1 - decay) * weights`
            let _ng = tch::no_grad_guard();
            let weights = m.vs.variables();
            for (name, mut e) in self.ewa.vs.variables() {
                let _ = e.lerp_(&weights[&name], 1.0 - decay);
            }
        }
        clock.lap(StepPhase::Average);
        losses
    }

    fn to_host(losses: [Tensor; 3]) -> (f32, f32, f32) {
        let mut out = [0f32; 3];
        Tensor::stack(&losses, 0).detach().to_device(Device::Cpu).copy_data(&mut out, 3);
        (out[0], out[1], out[2])
    }

    fn optimizer(vs: &nn::VarStore, lr: f64, wd: f64) -> Result<nn::Optimizer> {
        nn::AdamW { beta1: 0.9, beta2: 0.999, wd, eps: 1e-8, amsgrad: false }.build(vs, lr).map_err(err)
    }

    pub fn shared_model(&self) -> SharedModel {
        Arc::clone(&self.model)
    }

    /// See [`crate::training::AlphaZeroTrainer::set_value_bias`].
    pub fn set_value_bias(&mut self, bias: f64) {
        let m = lock(&self.model);
        let _mps = mps_guard(m.device);
        let variables = [&m.vs, &self.ewa.vs].into_iter().flat_map(nn::VarStore::variables);
        let biases = variables.filter(|(name, _)| name.ends_with(VALUE_BIAS));
        tch::no_grad(|| biases.for_each(|(_, mut value_bias)| drop(value_bias.fill_(bias))));
    }

    pub fn set_learning_rate(&mut self, lr: f64) {
        self.opt.set_lr(lr);
    }

    pub fn set_weight_decay(&mut self, wd: f64) {
        self.opt.set_weight_decay(wd);
    }

    /// Re-creates the optimizer (fresh moment estimates) and restarts the weight average, e.g.
    /// after the weights were reset.
    pub fn reset_optimizer(&mut self, lr: f64, wd: f64) -> Result<()> {
        {
            let m = lock(&self.model);
            self.opt = Self::optimizer(&m.vs, lr, wd)?;
        }
        self.reset_ewa()
    }

    /// A training step ([`Self::step`]) on a batch of floats; returns its `(total, policy, value)`
    /// losses. With `times`, the step's phases are timed into them.
    pub fn train_step(
        &mut self,
        states: &[f32],
        policies: &[f32],
        values: &[f32],
        b: usize,
        average: Option<f64>,
        times: Option<&mut StepTimes>,
    ) -> Result<(f32, f32, f32)> {
        let device = self.device();
        let _mps = mps_guard(device);
        let mut clock = PhaseClock { times, device, since: Instant::now() };
        let batch = Self::batch(device, states, policies, values, b);
        clock.lap(StepPhase::Upload);
        let losses = Self::to_host(self.step(&batch, average, &mut clock));
        clock.lap(StepPhase::ReadBack);
        Ok(losses)
    }

    /// A training step ([`Self::step`]) on a batch whose inputs and policies are one-hot; returns
    /// its `(total, policy, value)` losses as a tensor on the device, which a caller reads when
    /// it can wait for the step ([`mean_losses`]).
    pub fn train_step_hot(&mut self, batch: &HotBatch, average: Option<f64>, times: Option<&mut StepTimes>) -> Tensor {
        let device = self.device();
        let _mps = mps_guard(device);
        let mut clock = PhaseClock { times, device, since: Instant::now() };
        let batch = Self::hot_batch(device, batch);
        clock.lap(StepPhase::Upload);
        let losses = Tensor::stack(&self.step(&batch, average, &mut clock), 0).detach();
        clock.lap(StepPhase::ReadBack);
        losses
    }

    fn device(&self) -> Device {
        lock(&self.model).device
    }

    /// `(total, policy, value)` losses of the current and of the EWA weights, without training.
    pub fn eval_losses(&self, states: &[f32], policies: &[f32], values: &[f32], b: usize) -> Result<[(f32, f32, f32); 2]> {
        let m = lock(&self.model);
        let _mps = mps_guard(m.device);
        let _ng = tch::no_grad_guard();
        let batch = Self::batch(m.device, states, policies, values, b);
        Ok([&m.net, &self.ewa.net].map(|net| Self::to_host(Self::losses(net, &batch))))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let m = lock(&self.model);
        let _mps = mps_guard(m.device);
        m.vs.save(path).map_err(err)
    }

    /// Loads weights; the weight average restarts at them. A file of a network without sequences
    /// as moves may start a network with them: its outputs for them stay as made, at zero.
    pub fn load(&mut self, path: &Path) -> Result<()> {
        {
            let mut m = lock(&self.model);
            let _mps = mps_guard(m.device);
            let missing = m.vs.load_partial(path).map_err(err)?;
            if let Some(name) = missing.iter().find(|name| !name.starts_with("sequence_fc")) {
                return Err(candle_core::Error::Msg(format!("{}: no weights for {name}", path.display())));
            }
        }
        self.reset_ewa()
    }

    pub const fn net_config(&self) -> &AlphaZeroNetConfig {
        &self.cfg
    }
}
