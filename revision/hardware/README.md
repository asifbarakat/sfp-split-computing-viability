# Hardware evidence and replay protocol

## Check the measurements without equipment

From revision/ run the commands below with Python 3.12 and assertions enabled. They require no device access or network connection.

    python hardware/audit.py
    python regenerate_tables.py

The first checks 30 fleet trials against ten saved cell checkpoints, 16 single-stream workloads against the single-stream checkpoint, 54 Pi energy trials, four paired TLS sessions across five paths and two blackout policies. It writes generated/hardware/. The second writes generated/tables/ and compares the data rows with the archived table hashes. Selected CSV outputs are available in [evidence](../evidence/).

## Eight-worker fan-out

Use [the sustained server log](../pi5_results/b5_ubuntu_multicam_fine.json), [individual trials](../evidence/fleet-trials.csv) and [summaries](../evidence/fleet.csv). W counts physical workers and K counts simulated cameras. The host used four performance cores at W=4 and four performance plus four efficiency cores at W=8. Workers use single-thread inference. W=1 uses eight intra-op threads.

The 500 ms deadline covers server queueing through inference and NMS. Camera links and initial TCP receive are outside that interval. The workload replays a fixed frame over loopback at one frame per second per camera. Each load has three 30-second windows with a shared worker pool. A pass requires zero misses across all three. The table reports the mean of the three p95 values and the largest trial miss rate. Per-frame timestamps were not saved, so a pooled p95 cannot be recovered. Late counts in the CSVs are inferred from rounded percentages and submitted frame counts.

At W=8, JPEG Q75 and 6-bit SFP both passed at K=32. JPEG failed at 34 and SFP failed at 64. For SFP at 64 the mean trial p95 was 3358.85 ms and the worst miss rate was 89.32%. Intermediate SFP loads were not measured in the sustained campaign. At W=4 the highest observed passes were 26 for JPEG and 48 for SFP. The tests do not resolve the intervening one-camera steps before 28 and 50.

The [earlier sweep](../pi5_results/b5_ubuntu_multicam.json) used shorter windows. The earlier 64-camera SFP result is retained for comparison. Test duration, warmup, worker setup and collection changed together. The audit flags trial 3 at W=4 K=50 and W=8 K=64 because summed mean service work divided by worker count exceeds the recorded wall time. Raw values are retained for audit. Exclude throughput and energy at those overload points. All three trials in each cell missed deadlines independently of this flag.

## Energy accounting

The [Ubuntu single-stream log](../pi5_results/b5_ubuntu_single.json) includes package idle windows, pre-soaks, retries where recorded, and three-trial results. The Windows gate records document the failed idle stability check and exclude the local device path. All reported server comparisons use Ubuntu. The single-stream repeatability check is distinct from variability in the repeated fleet windows. The W=8 K=32 SFP fleet energy has a 5.36% maximum trial deviation from its mean.

For fleet energy subtract idle watts times wall seconds divided by completed frames from package joules per frame. For the Pi use mean watts less idle watts, multiplied by elapsed seconds and divided by frames. Small rounding differences are expected. The [combined estimates](../evidence/matched_energy.csv) add separately measured Pi and server dynamic compute energies and omit radio transmission. The stock comparison uses [the original stock session](../pi5_results_from_pi/b4_pi5_energy_stock.json) for both JPEG Q75 and SFP. The sensitivity column substitutes only the SFP anchor from [the patch session](../pi5_results_from_pi/b4_pi5_energy_patch_stock.json). The patch contains the trained AE. Historical AE proxy measurements remain in the original logs.

## Acquisition source and limitations

The scripts next to this guide are the field kit versions. The earlier/ directory preserves earlier suite sources and the earlier single-stream log. The two single-*.json arrays contain only ordered numeric energy readings from the two single-stream console runs. replay_kib.json records the two payload sizes printed during the fine sweep. The eleven partial JSON files in checkpoints/ are saved measurement checkpoints. The original console transcripts, machine identifiers, certificates, private keys, package bundles, weights and images are excluded. Raw RAPL counter streams and PMIC sample streams are not available in the saved summaries.

For protocol inspection see b5_server_ubuntu_suite.py (single, multicam-fine with duration 30, hil-dual), b4_pi5_suite.py (tls-compare, blackout, energy-patch), check.py, outage.sh and launchers/. The launchers document the original offline kit layout and require external assets. They are not the offline verification commands. They can change CPU configuration, access device counters or interrupt a network interface. Use only a dedicated lab setup. Supply the actual test endpoint explicitly. The default address in the suite is an example. The [Ubuntu package list](ubuntu-packages.txt) and [input hashes](external-inputs.sha256) identify the field environment and assets. Keep the kit modules together as the acquisition version of eval_core.py selects bus.jpg.
