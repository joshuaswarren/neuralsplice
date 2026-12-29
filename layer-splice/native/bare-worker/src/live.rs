//! The CUDA engine implementation of [`crate::MailboxEngine`] (GB10 host,
//! `live` feature). One process owns the whole model: no borrowed SHM
//! slices past ack, no CPU reference substitution.

use bare_model::dflash2::{DFlash2Config, DFlash2Engine};
use bare_model::engine::MAX_VERIFY_B;
use bare_model::lora::AdapterFingerprint;
use bare_model::model_engine::{BareModelEngine, SpecTargetEngine};
use bare_model::qwen4_cache::{Qwen4CacheMetadata, Qwen4Snapshot};
use bare_model::qwen4_engine::{ExpertMode, Qwen4Engine, Qwen4TapMode};
use bare_model::qwen4_spec::{generate_dflash2_greedy, SpecOptions};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

use crate::{wire, Args, MailboxEngine};

fn tap_mode_u8(mode: Qwen4TapMode) -> u8 {
    match mode {
        Qwen4TapMode::AttnHcMixInput => 1,
        Qwen4TapMode::AttnHcMixNext => 2,
        Qwen4TapMode::StreamMean => 3,
        Qwen4TapMode::Stream0 => 4,
    }
}

/// Which mechanism produced the pending rows: the native batched verify
/// (commit by retained count) or the 9-row serial replay (restore the
/// snapshot, then serially re-run the retained chain).
enum PendingPath {
    Native,
    Serial { snapshot: Qwen4Snapshot },
}

pub struct LiveBare {
    engine: Qwen4Engine,
    drafter: DFlash2Engine,
    /// Rows of the last verify block, until COMMIT resolves them.
    pending_rows: Option<Vec<u32>>,
    pending_path: Option<PendingPath>,
    eos: Vec<u32>,
    args: Args,
    model_hash: u64,
}

fn metadata(args: &Args, model_hash: u64) -> Qwen4CacheMetadata {
    let mut fp = [0u8; 16];
    fp[..8].copy_from_slice(&model_hash.to_le_bytes());
    Qwen4CacheMetadata {
        checkpoint_fingerprint: fp,
        fp8_dense: args.fp8_dense,
        w4a4_experts: !args.w4a16_experts,
        tap_layer_ids: args.tap_layers.clone(),
        tap_mode: args.tap_mode,
    }
}

impl LiveBare {
    pub fn build(args: &Args, model_hash: u64) -> Self {
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let mut engine = Qwen4Engine::load_cuda_on_device_with_prefill_rows(
            &args.model,
            args.ordinal,
            args.max_seq_len,
            args.fp8_dense,
            if args.w4a16_experts {
                ExpertMode::W4A16
            } else {
                ExpertMode::W4A4
            },
            args.tap_layers.clone(),
            match args.tap_mode {
                1 => Qwen4TapMode::AttnHcMixInput,
                2 => Qwen4TapMode::AttnHcMixNext,
                3 => Qwen4TapMode::StreamMean,
                4 => Qwen4TapMode::Stream0,
                other => panic!("invalid tap mode {other}"),
            },
            &guard,
            args.prefill_rows.unwrap_or(1024),
        )
        .expect("load_cuda_on_device_with_prefill_rows");
        assert!(
            engine.is_device_resident(),
            "engine is not device-resident: CPU reference substitution is rejected"
        );
        let cfg = DFlash2Config::from_dir(&args.dflash).expect("DFlash2 config");
        assert!(
            (2..=8).contains(&cfg.block_size),
            "DFlash2 block_size must be in 2..=8"
        );
        let mut drafter = DFlash2Engine::load(&args.dflash, &engine, &guard, args.max_seq_len)
            .expect("load DFlash2 drafter");
        let max_k = cfg.block_size.saturating_sub(1).max(1);
        let accept_ms: Vec<(usize, bool)> = (1..=max_k + 1).map(|m| (m, false)).collect();
        engine
            .prewarm_accept_graphs(&accept_ms)
            .expect("prewarm accept graphs");
        drafter
            .prewarm_draft_graphs(&engine, 1..=max_k)
            .expect("prewarm draft graphs");
        let eos = engine.eos_token_ids().to_vec();
        // The guard's reservations live for the process lifetime; leaking
        // it keeps the reserved headroom reserved.
        std::mem::forget(guard);
        Self {
            engine,
            drafter,
            pending_rows: None,
            pending_path: None,
            eos,
            args: args.clone(),
            model_hash,
        }
    }

    fn snapshot(&self) -> Result<Qwen4Snapshot, String> {
        self.engine
            .capture_snapshot(Some(&self.drafter), metadata(&self.args, self.model_hash))
    }
}

impl MailboxEngine for LiveBare {
    fn resolve_pending(&mut self) {
        self.commit_trim(0);
    }

    /// COMMIT(trim): retained = S - trim, resolved exactly once. For the
    /// serial (9-row) path the retained chain is replayed serially from
    /// the snapshot; for the native path commit_verified advances
    /// directly. A fully discarded block (retained 0) leaves the engine
    /// untouched: verify never advances.
    fn commit_trim(&mut self, trim: u32) {
        let rows = match self.pending_rows.take() {
            Some(r) => r,
            None => return,
        };
        let retained = rows.len().saturating_sub(trim as usize);
        match self.pending_path.take() {
            Some(PendingPath::Serial { snapshot }) => {
                self.engine
                    .restore_snapshot(&snapshot, Some(&mut self.drafter))
                    .expect("restore serial snapshot");
                for (i, row) in rows.iter().take(retained).enumerate() {
                    if i == 0 {
                        let _ = self.engine.prefill(&[*row]).expect("replay prefill");
                    } else {
                        let _ = self.engine.decode_step(*row).expect("replay decode");
                    }
                }
            }
            _ => {
                if retained > 0 {
                    self.engine
                        .commit_verified(retained)
                        .expect("commit_verified");
                }
            }
        }
    }

    fn reset_all(&mut self) {
        self.pending_rows = None;
        self.pending_path = None;
        self.engine.reset_caches().expect("reset_caches");
    }

    /// VERIFY: native verify for <= 8 rows; snapshot + serial replay for a
    /// 9-row K = 8 block. Never clips, never issues a 9-row native verify.
    fn verify_rows(&mut self, rows: &[u32]) -> Result<Vec<u32>, String> {
        if rows.is_empty() {
            return Err("VERIFY needs at least the anchor row".into());
        }
        if rows.len() <= MAX_VERIFY_B {
            let (argmax, _taps) = self.engine.verify_block_argmax(rows)?;
            self.pending_rows = Some(rows.to_vec());
            self.pending_path = Some(PendingPath::Native);
            Ok(argmax)
        } else {
            // Serial math: snapshot, then decode the rows one by one,
            // collecting the per-row argmaxes. The snapshot rides on COMMIT
            // for the retained replay.
            let snapshot = self.snapshot()?;
            let mut out = Vec::with_capacity(rows.len());
            out.push(self.engine.prefill(&[rows[0]])?);
            for row in &rows[1..] {
                out.push(self.engine.decode_step(*row)?);
            }
            self.pending_rows = Some(rows.to_vec());
            self.pending_path = Some(PendingPath::Serial { snapshot });
            Ok(out)
        }
    }

    fn draft(&mut self, anchor: u32, k: usize) -> Result<Vec<u32>, String> {
        let start_pos = self.engine.pos();
        self.drafter.draft_block(&self.engine, anchor, start_pos, k)
    }

    fn greedy(&mut self, rows: &[u32]) -> Result<u32, String> {
        self.engine.prefill(rows)
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn snapshot_wire(&self, _model_hash: u64) -> Result<wire::WireSnapshot, String> {
        let snap = self.snapshot()?;
        Ok(wire::WireSnapshot {
            checkpoint_fingerprint: snap.checkpoint_fingerprint,
            adapter_fingerprint: snap.adapter_fingerprint(),
            fp8_dense: snap.fp8_dense,
            w4a4_experts: snap.w4a4_experts,
            tap_mode: snap.tap_mode,
            tap_layer_ids: snap.tap_layer_ids.iter().map(|t| *t as u32).collect(),
            pos: snap.pos as u64,
            tokens: snap.tokens.clone(),
            logits: snap.logits.clone(),
            tensors: [
                snap.linear_conv_bf16.clone(),
                snap.linear_ssm_f32.clone(),
                snap.qsa_k_bf16.clone(),
                snap.qsa_v_bf16.clone(),
                snap.qsa_indexer_block_keys_bf16.clone(),
                snap.qsa_indexer_raw_tail_bf16.clone(),
                snap.ple_token_hist_u32.clone(),
                snap.ple_conv_hist_bf16.clone(),
            ],
            drafter_ring: snap.drafter_payload.clone(),
        })
    }

    fn restore_wire(&mut self, w: &wire::WireSnapshot, model_hash: u64) -> Result<(), String> {
        let mut wire_fp = [0u8; 8];
        wire_fp.copy_from_slice(&w.checkpoint_fingerprint[..8]);
        if u64::from_le_bytes(wire_fp) != model_hash {
            return Err(
                "model hash mismatch: the snapshot belongs to a different model directory".into(),
            );
        }
        let fresh = self.engine.active_lora_fingerprint();
        if w.adapter_fingerprint != fresh {
            return Err(format!(
                "adapter fingerprint mismatch: snapshot {:?} vs loaded {:?}",
                w.adapter_fingerprint, fresh
            ));
        }
        // Qwen4Snapshot has no public constructor; take the engine's own
        // (empty-state) capture for the private fields, then overwrite the
        // public payload with the wire data and re-tag the adapter.
        let mut snap = self
            .engine
            .capture_snapshot(None, metadata(&self.args, model_hash))?;
        snap.tokens = w.tokens.clone();
        snap.pos = w.pos as usize;
        snap.logits = w.logits.clone();
        snap.linear_conv_bf16 = w.tensors[0].clone();
        snap.linear_ssm_f32 = w.tensors[1].clone();
        snap.qsa_k_bf16 = w.tensors[2].clone();
        snap.qsa_v_bf16 = w.tensors[3].clone();
        snap.qsa_indexer_block_keys_bf16 = w.tensors[4].clone();
        snap.qsa_indexer_raw_tail_bf16 = w.tensors[5].clone();
        snap.ple_token_hist_u32 = w.tensors[6].clone();
        snap.ple_conv_hist_bf16 = w.tensors[7].clone();
        snap.drafter = None;
        // The opaque engine-side drafter L1 snapshot cannot cross a
        // process boundary; the canonical ring payload rides the wire
        // and the fresh engine rebuilds its ring through the restore.
        snap.drafter_payload = w.drafter_ring.clone();
        snap.checkpoint_fingerprint = w.checkpoint_fingerprint;
        snap.fp8_dense = w.fp8_dense;
        snap.w4a4_experts = w.w4a4_experts;
        snap.tap_layer_ids = w.tap_layer_ids.iter().map(|t| *t as usize).collect();
        snap.tap_mode = w.tap_mode;
        let snap = snap.with_adapter(w.adapter_fingerprint);
        self.engine.restore_snapshot(&snap, Some(&mut self.drafter))
    }
}

/// --serial-golden: the untouched public driver over the same engines,
/// writing the raw id sequence as JSON. This is the parity reference the
/// mailbox path must reproduce token for token.
pub fn serial_golden(args: &Args) -> ! {
    let model_hash = crate::model_dir_hash(&args.model);
    let mut bare = LiveBare::build(args, model_hash);
    bare.resolve_pending();
    let opts = SpecOptions {
        max_new_tokens: args.golden_max_new,
        draft_steps: args.draft_steps,
    };
    let out = generate_dflash2_greedy(
        &mut bare.engine,
        &mut bare.drafter,
        &args.golden_prompt,
        opts,
        None,
    )
    .expect("generate_dflash2_greedy");
    let mut doc = String::from("{\"token_ids\":[");
    for (i, id) in out.generation.token_ids.iter().enumerate() {
        if i > 0 {
            doc.push(',');
        }
        doc.push_str(itoa(*id).as_str());
    }
    doc.push_str("]}");
    std::fs::write(
        args.serial_golden
            .as_ref()
            .expect("serial_golden needs a path"),
        doc,
    )
    .expect("write golden");
    std::process::exit(0);
}

fn itoa(v: u32) -> String {
    v.to_string()
}

// Silence the unused-adapter-fp warning surface: adapter equality rides
// the wire fingerprint compare above.
#[allow(dead_code)]
fn _assert_snapshot_fields_public(s: &Qwen4Snapshot) -> AdapterFingerprint {
    s.adapter_fingerprint()
}
