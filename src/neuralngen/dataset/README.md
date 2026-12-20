# Data loading

BaseDataset builds a regular grid per split. The CAMELS readers supply observations, forcing data and static attributes. Use batches() from batches.py to collate equal-length rows with dates, basin IDs and warm-up offsets. See the [data guide](../../../README.md#data-and-evaluation).
