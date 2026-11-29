# Training the cube on Vertex AI

The RunPod image ([Dockerfile](../Dockerfile)) also runs as a Vertex AI custom job. The job
replaces the image's start command (SSH server + Browser Lab) with the headless `train_rubiks`
and ends when it does. There is no lab UI: progress goes to the job's log, checkpoints to a
bucket.

| | |
|---|---|
| Project | `rosi-487402`, region `europe-west4` |
| GPU quota | 1 × NVIDIA T4 for custom training |
| Machine | `n1-standard-8` (8 vCPUs, 30 GB) + 1 T4 |
| Bucket | `gs://rosi-487402-mcts`, mounted in the job at `/gcs/rosi-487402-mcts` |
| Image | `europe-west4-docker.pkg.dev/rosi-487402/ghcr/monadegmailcom/mcts-runpod:<commit>` |
| Job configs | [vertex/cube-test.yaml](../vertex/cube-test.yaml), [vertex/cube-train.yaml](../vertex/cube-train.yaml) |

## Setup (done once, Nov 29, 2026)

- APIs: Vertex AI, Cloud Storage and Artifact Registry are enabled.
- **Bucket** `gs://rosi-487402-mcts` in `europe-west4`: uniform bucket-level access, public access
  prevented, the default 7-day soft delete.
- **Artifact Registry** repository `ghcr` in `europe-west4`: a *remote* repository with upstream
  `https://ghcr.io`. Vertex pulls `…/ghcr/monadegmailcom/mcts-runpod:<tag>` through it. On the
  first pull it fetches the image from GitHub and keeps a copy (about 12 GB stored), so there is
  nothing to copy or push from here. This works because the GitHub package is public.
- **Permissions:** none added. Jobs run as the Vertex AI Custom Code Service Agent
  (`service-712444180505@gcp-sa-aiplatform-cc.iam.gserviceaccount.com`), whose project role can
  already download from Artifact Registry and read and write objects in the project's buckets.

## Before the first job

1. **Build the image** with `train_rubiks` in it ([docker/mcts-build](../docker/mcts-build)
   builds both binaries). Push the commit, then:

   ```bash
   gh workflow run docker.yml
   ```

   The image tag is the commit's short hash (`git rev-parse --short=7 HEAD`).
2. **Upload the starting checkpoint:**

   ```bash
   gcloud storage cp checkpoints/rubiks_run1_iter0030.safetensors gs://rosi-487402-mcts/checkpoints/
   ```

3. **Put the tag into the job config:** replace `IMAGE_TAG` in the YAML file.

## Running a job

```bash
gcloud ai custom-jobs create --region=europe-west4 --display-name=cube-test --config=vertex/cube-test.yaml
```

```bash
gcloud ai custom-jobs stream-logs <job-id> --region=europe-west4
```

```bash
gcloud ai custom-jobs cancel <job-id> --region=europe-west4
```

- **Billing starts** when the machine is provisioned, image pull included, and ends with the job.
  `scheduling.timeout` in each config caps a job that hangs.
- **The first test job** (10 training minutes, 3 iterations) answers two questions:
  - Does the CUDA 12.8 image run on the T4? The log's device line must name CUDA. `train_rubiks`
    falls back to the CPU silently when it sees no GPU.
  - How fast is it? Compare the sims/s and seconds per iteration with the M4 (110–140k sims/s,
    about 80 s per iteration without evaluation).
- **Backend `tch` only:** the image compiles candle's CUDA kernels for compute capability 8.0;
  the T4 has 7.5.
- **Checkpoints** go to `gs://rosi-487402-mcts/checkpoints/<save>.safetensors` after every
  iteration, so a cancelled job loses at most one iteration. Continue with `init=<save>.safetensors`.

## Cost (unverified)

List prices were not checked. As a rough guide: a T4 plus `n1-standard-8` for Vertex training is
in the order of $1 per hour, so the test job costs well under $1, image pull included. The cached
image in Artifact Registry costs about $1 per month; checkpoints in the bucket cost cents.

## Open questions

- Whether one T4 with 4 physical cores is faster than the M4 at all. The test job tells.
- The `latest` tag: the workflow tags every build `latest`, whichever branch it builds. Vertex
  jobs use commit tags and are not affected, but a RunPod pod started from `latest` would run
  whatever branch was built last.
