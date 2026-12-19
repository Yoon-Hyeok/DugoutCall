# DugoutCall revised roadmap

## Product direction
Statcast-first baseball coaching decision support. Motion Lab is an independent, optional analysis tool, not an input to substitution recommendations without validation.

## Preserve existing work
Keep the existing React/Vite app, player Savant data, motion viewer and discovery scripts. Pause expansion of external video providers. Do not treat candidate metadata as verified footage or permission.

## Milestones
1. Motion Lab MVP: local authorized clip upload, server-side pose extraction, quality feedback, playback and explicit estimated-3D labeling. Start with single-subject clips; no automatic player identification claims.
2. Motion quality: per-joint confidence, timestamps, missing-data handling, manual action boundaries, then validated automatic segmentation. Compare against manually annotated clips.
3. Decision model audit: inspect existing pinch-hitter and pitcher-change logic, define prediction targets and baselines, avoid future-data leakage.
4. Historical backtesting: chronological train/test split, calibration, log loss/Brier score for probabilistic targets, and uncertainty. Observed outcomes do not identify counterfactual substitution outcomes.
5. Matchup analytics: handedness, pitch type, sample size and shrinkage; explain recommendation drivers.
6. Reporting and deployment: reproducible data pipeline, tests, documentation and portfolio demo.

## Acceptance criteria for first milestone
- Authorized local MP4/MOV/WebM input, bounded upload size and duration.
- Reject unreadable or low-quality clips with actionable feedback.
- Display estimated motion synchronized to original timestamps.
- No claim of measured biomechanics, injury risk or official Statcast motion.
- Test on permitted footage before publishing any player-linked sample.

## Architecture proposal
React/Vite frontend; local FastAPI analysis service; OpenCV and MediaPipe initially. Keep existing static player data. Add persistence only after MVP validation.

This roadmap is a design decision, not evidence of completed implementation or measured model performance.
