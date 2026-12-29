# Edge vision and audio on the ASUS UGen300 and DGX Spark

How much of each frame interval goes to the host and USB? When does a cached tile hide a person? Does the audio encoder delay local text generation? These are experiments, not performance claims.

## First run

From the checkout root, use Python 3.11+ and NumPy. The synthetic run needs no HailoRT, camera, model, GPU or network.

```sh
python3 -m benchmarks.ugen300 --dry-run
python3 -m benchmarks.ugen300 --dry-run spatial --resolution 4k
python3 -m unittest discover -s tools -p 'test_ugen300*.py'
```

The first command exercises all four comparisons. `mode: synthetic` identifies pixel-derived mock detections and simulated audio/decode. Never use its timings in a hardware chart. Tests include negative controls for lost work, bad tensors, stale compiler data and decode regressions.

## Prepare the Spark

1. Follow the [AArch64 USB preflight](../../layer-splice/tier2-ane/README.md#hailo-10h-usb-policy-tile-experimental). Use matching HailoRT 5.3.x or 5.5.x components. Run `python3 layer-splice/tier2-ane/hailo_spark.py` as the intended user. Connect exactly one dongle directly. The hardware command repeats the check and binds its USB ID. It never falls back to a CPU detector.
2. Supply approved **Hailo-10H** binaries. Run `hailortcli parse-hef` on each file. Save the compiler version, calibration set, class order, quantization, optimization settings and placement reports. An HEF for a different Hailo chip is not interchangeable. The harness neither downloads weights nor changes drivers or services.
3. Prepare the inputs below. Archive `git rev-parse HEAD`, `lsusb -t`, power mode, clocks, firmware, ambient temperature and the command line alongside each JSON file. Record any other device on the same root hub.

[ASUS specifies](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/techspec/) a 10 Gbit/s USB 3.1 Gen 2 interface and peak 40 TOPS INT4. A USB4 host port does not change the dongle link. Report the negotiated device rate in `hardware.ugen300`. Neither the peak rate nor the 8 GB LPDDR4 capacity measures on-chip SRAM.

### Vision data and HEFs

Use original, sequential 1920x1080 or 3840x2160 frames. For example, export a constant-resolution clip without resizing or duplicating frames:

```sh
ffmpeg -i gate.mp4 -map 0:v:0 -fps_mode passthrough -pix_fmt rgb24 -f rawvideo gate.rgb
```

`--video` is a memory-mapped, headerless RGB24 file. Use `--resolution 1080p` or `--resolution 4k`. `--labels` is a JSON array in presentation order, one array per **source** frame. Each box is `[x1,y1,x2,y2,class_id]`, with exclusive maxima, source pixels and zero-based HEF class IDs. Example for three frames:

```json
[[[100,200,120,224,0]],[],[[104,202,124,226,0]]]
```

Use exhaustive labels. Empty arrays mean confirmed negatives. Temporal and spatial runs require labels. Pipeline timing can omit them, but then quality is null. Keep validation clips separate from threshold tuning. Include quiet scenes, crowds, camera motion, occlusion, light changes and small targets that cross seams.

Both detector variants need batch one and the same HWC RGB uint8 input, weights, training preprocessing and class order. Use a model that expects 0-255 RGB and embeds any normalization. The host uses nearest-neighbor letterbox with pad 114. Configure compatible score and IoU thresholds (defaults 0.25 and 0.5).

- `--raw-hef`: export YOLOv8 before NMS. Supply separate HWC DFL logits and post-sigmoid class scores at each scale. HailoRT converts outputs to float32. The decoder also accepts a single normalized pre-NMS `N x 6` xyxy, score, class tensor.
- `--fused-hef`: compile the corresponding detector with one HailoRT `HAILO_NMS_BY_CLASS` output. Use an export that accepts score and IoU overrides. [HailoRT bindings](https://github.com/hailo-ai/hailort/blob/v5.5.0/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py) return per-class yxyx and score rows. Check the compiler report before attributing any postprocessing to the NPU. The runtime can execute NMS on the host.

## 1. Where does the frame interval go?

```sh
python3 -m benchmarks.ugen300 --hardware pipeline --video gate.rgb --labels gate.json \
  --raw-hef yolo-raw.hef --fused-hef yolo-nms.hef --frames 300 --warmup 20 --pairs 10 > pipeline.json
```

A copies each frame, letterboxes into staging memory, copies into one bound input, waits, decodes and runs class-aware NMS. B writes directly into alternating, permanently bound inputs. It submits two jobs before consuming the oldest output and drains the tail in order. This removes the extra host staging copies. USB still transfers data. The Python API cannot establish end-to-end DMA zero-copy.

Repeat separately with `--usbmon` if the operator has read access to the kernel's `usbmon/<bus>u` debugfs file. Use a dedicated bus. The reader filters the dongle address and retains no payloads. It pairs bulk submits with completions by tag, direction and endpoint. `usb.in` and `usb.out` report completed bytes and p50/p95 turnaround in microseconds per paired URB (USB request block). Inspect `unpaired` and kernel drop counters. Reject traces with losses. Requests can overlap, and pending reads can include device time. Do not sum durations or label them pure wire time. Use the untraced run for FPS and CPU comparisons. Without a trace, `usb` is null.

## 2. When do static tiles become stale?

```sh
python3 -m benchmarks.ugen300 --hardware temporal --video gate.rgb --labels gate.json \
  --fused-hef yolo-nms.hef --tile 640 --overlap 64 --key-interval 30 --threshold 0.1 > temporal.json
```

A refreshes every tile. B refreshes the first frame, every keyframe and tiles that change beyond the RGB threshold. Compare against the last refresh so slow drift accumulates. The default caches tile detections. For true intermediate reuse, replace `--fused-hef` here with `--backbone-hef backbone.hef --head-hef head.hef`. Use one float32 feature tensor with matching semantic layout across the split. The head must produce raw detector outputs. Both arms run the head on every tile. A cache hit avoids only the backbone, and includes the cost of sending the stored features back. This is analogous to prefix reuse, but a nonzero threshold is lossy.

Add `--energy-uj` with a path to a monotonically increasing microjoule counter. Use an isolated, calibrated meter and record its physical scope, integration period and uncertainty. The harness reads both boundaries, rejects flat or wrapped counters, and reports joules per clip and mean watts. Without a meter energy is null. `inference_fraction_saved` counts skipped detector or backbone calls, never joules or total FLOPs. Inspect `head_inferences` separately. Sweep threshold and key interval against missed arrivals, mAP and energy per frame.

## 3. Do small objects survive downscaling?

```sh
python3 -m benchmarks.ugen300 --hardware spatial --resolution 4k --video yard.rgb --labels yard.json \
  --fused-hef yolo-nms.hef --tile 640 --overlap 96 --sram-report yolo-sram.json > spatial.json
```

A letterboxes the whole frame once. B uses overlapping source windows that fit the same HEF. Both run one job at a time. The planner clips boundary tiles to the frame. B maps boxes to source coordinates. It removes seam fragments at least half contained in a complete same-class box, then applies class-aware NMS. It does not join two partial views into a larger box.

Sweep overlap 0, 32, 64 and 96 pixels. Compare small-object recall, seam errors, tile count and latency. Repeat on 1080p and 4K without changing the model.

The compiler fixes the resident graph and memory schedule. Changing crop size does not recompile it. The optional `--sram-report` is a JSON object with `hef_sha256` (hex), `peak_sram_bytes` and `budget_bytes` (positive integers). Transcribe comparable numbers from the build report for that exact HEF. A hash mismatch or exceeded budget stops the run. Omit the file if placement data is unavailable. In that case report only fixed-input tiling, with no SRAM measurement claim.

## 4. Does NPU audio affect GB10 decode?

Use an approved model already loaded in a local `llama-server`. Reserve the server for one client. Keep the model, prompt, context size, GPU layers, batch size and power mode fixed. Check the server log for GB10 layer placement. `nvidia-smi` identifies the GPU but does not prove that it runs the model.

```sh
ffmpeg -i conversation.flac -ac 1 -ar 16000 -c:a pcm_s16le speech.wav
python3 -m benchmarks.ugen300 --hardware audio --kind vad --audio-hef vad.hef \
  --wav speech.wav --endpoint http://127.0.0.1:8080 --model "$LOCAL_MODEL_ID" \
  --tokens 256 --pairs 10 --margin 0.03 > vad.json
python3 -m benchmarks.ugen300 --hardware audio --kind whisper --audio-hef encoder.hef \
  --wav speech.wav --endpoint http://127.0.0.1:8080 --model "$LOCAL_MODEL_ID" \
  --tokens 256 --pairs 10 --margin 0.03 > encoder.json
```

Measure VAD and the Whisper encoder separately. Neither test includes an ASR text decoder. Compare the HEF outputs against a trusted implementation on the same speech and silence before any throughput study. Keep the audio private. Report speech misses or encoder error separately from speed.

Use one float32 input and one float32 output. Each B arm starts at the beginning of a prebuffered, mono 16 kHz PCM16 WAV. The host pads the last block with zeros and loops the clip if needed.

- **VAD:** supply a stateless HEF for 480 waveform samples every 30 ms. It must return one speech probability. Stateful models that require separate state tensors need a different export.
- **Whisper:** supply a 30-second encoder for 80 x 3000 log-Mel values or their transpose. The host computes the centered 400-point STFT with a periodic Hann window, 160-sample hop and Slaney filters. The HEF returns embeddings with 1,500 time steps. One window arrives immediately and the next after 30 seconds. Short runs test a single burst. Use longer decodes for sustained load.

The client checks the model ID against `/v1/models` and warms both paths. It requests a fixed greedy stream from native `/completion`, with prompt caching off and EOS ignored. It rejects short generations, unusable timings and text differences. A measures the server's decode tokens/s alone. B starts a paced worker after the first streamed token. Per-chunk `samples` contain seconds from that token to HEF submission, return and output processing, followed by the probability or embedding checksum.

Set `--margin` before collection. The example tests a 3% loss. Require actual inference overlap, all scheduled chunks, no missed period deadlines and a stream window covering at least 90% of the expected decode time. Use at least six pairs. `non-inferior` means the lower bound of the paired 95% interval for B/A reaches 0.97. `slower` means the upper bound falls below 0.97. Otherwise the result is `inconclusive`. Inspect `runs` and `infer_overlap_s` before drawing a conclusion. A pass applies only to this model, server configuration and audio load.

## Analysis and publication

1. Set a latency budget, a maximum recall loss and a decode margin before the run. Choose the number of pairs from a separate pilot. Use independent clips from multiple cameras. Include the worst scene as well as pooled results.
2. Keep each JSON file and its command. `sha256` identifies the inputs. Vision `runs` alternate AB and BA. Each arm starts with a fresh model and untimed warmup. The first measured frame starts with an empty cache. The test includes host work from RGB frame access to final boxes. It excludes video decode, model setup and scoring. Preload the video into the file cache for steady-state tests.
3. Use `mean_fps` for clip throughput. `fps.p50` and `fps.p95` summarize reciprocal output intervals, including pipeline fill. High p95 FPS describes fast intervals. Use `latency_ms.p95` for slow frames. `samples` preserves frame order. Submit-to-callback time includes queue waits, USB and runtime work. `cpu_percent` counts process CPU time across threads, with 100% per core.
4. Report quality as B minus A. Match predictions in descending score order to one unused truth box per frame and class. AP uses 101 recall points. `map50_95` averages IoU thresholds 0.50 through 0.95 in steps of 0.05. `small_recall50` counts matched truths below 1,024 square pixels at IoU 0.50. It is null without small objects. This scorer has no crowd flags or per-image cap. Use the same confidence floor in both arms. Do not label these scores official COCO results.
5. Vision `fps_ratio_geomean` compares paired clip throughputs B/A. `fps_ratio_ci95` resamples whole pairs 10,000 times with seed 300. Fewer than six pairs give no interval. Repeating one clip estimates run noise only. For claims across scenes, also resample independent clips. Retain losses, invalid runs and their causes. Never substitute missing energy or trace data with zeros.
