# SVFOTOCOMP server prototype

## Deploy
Deploy this folder as a Docker web service. It needs persistent disk for `data/` and enough RAM/CPU for PyTorch, YOLO and EasyOCR. The first analysis downloads model weights.

## API
- `GET /health`
- `POST /api/jobs` multipart fields: `video`, `player_name`, `shirt_number`, optional `team_name`
- `GET /api/jobs/{job_id}`
- `GET /api/jobs/{job_id}/download`

This is an experimental jersey-number OCR pipeline, not reliable player identity recognition. It detects people with YOLO and reads digits inside upper-body crops with EasyOCR. It can miss numbers or confuse similar numbers. `team_name` is stored but not independently verified against an online roster yet. Job state is in memory; restarting the service loses status. Do not expose publicly without authentication, quotas, cleanup and persistent job storage. Configure MAX_UPLOAD_BYTES to match the host's request limits.
