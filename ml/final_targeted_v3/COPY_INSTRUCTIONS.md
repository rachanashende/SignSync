# Exact manual source copy

The outer PUBLIC_SOURCE_ALLOWLIST.csv/JSON maps each staged source file to its
repository-root destination, size and SHA256. Copy exactly those files, retaining
scripts/, ml/ and the referenced handoff/... preprocessing source path. Do not
flatten, copy only another delta, or copy local_inventory/check logs/private data.
If an existing destination differs, review that source change before replacing
it; do not silently overwrite a working frozen contract. The source SHA list
allows receipt checks. No Git command was executed or clone modified here.

Model source paths and transfer blockers are in the separate owner-local inventory.
The public asset URL template defaults every authorization flag to false; that
guard must reflect actual permission, not be bypassed as a debugging step.

Recommended private exclusions to merge manually with existing .gitignore:
dataset/, models/, results/, member3_private_transfer_*/, member3_raw471_team_*/,
**/restricted_local_only/, **/local_inventory/, *.npz, *.npy, *.keras, *.bin, *.task,
SavedModel directories, browser profiles, recordings, learned scale/calibration.
An ignore rule does not remove already tracked material. Use exact source paths
from the allowlist, never a directory-wide add of handoff/results/dataset.
