from importlib.metadata import metadata
from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold


def read_metadata(path, training=True):
    """Read metadata and return a pandas DataFrame.

    Required columns:
        Training: isic_id, patient_id, target
        Test: isic_id
    """
    # TODO: Read the CSV file
    # low_memory=False voorkomt dtype-waarschuwingen bij de grote metadata-CSV
    df_metadata = pd.read_csv(path, low_memory=False)


    # TODO: Check required columns and missing identifiers.
    if training:
        required_columns = ["isic_id", "patient_id", "target"]
    else:
        required_columns = ["isic_id"]

    missing_cols = [c for c in required_columns if c not in df_metadata.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    for col in required_columns:
        n_missing = df_metadata[col].isna().sum()
        if n_missing > 0:
            raise ValueError(f"Column '{col}' has {n_missing} missing values")

    if df_metadata["isic_id"].duplicated().any():
        raise ValueError("Duplicate isic_id values found")



    # TODO: Check that training targets contain only 0 and 1.
    if training:
        df_metadata["target"] = pd.to_numeric(
            df_metadata["target"], errors="coerce"
        )

        if df_metadata["target"].isna().any():
            raise ValueError("Missing or invalid target values")

        if not df_metadata["target"].isin([0, 1]).all():
            raise ValueError(
                f"Targets must be 0 or 1, found: {sorted(df_metadata['target'].unique())}"
            )
        df_metadata["target"] = df_metadata["target"].astype(int)

    return df_metadata

    raise NotImplementedError("TODO: read and validate metadata")




def split_metadata(metadata, seed=42):
    """Return training and validation DataFrames.

    do this because we want to split the data into 
    training and validation sets while ensuring that:
    Requirements:
        - No patient appears in both splits.
        - Both splits contain both target classes.
        - Every input row belongs to exactly one split.
        - The split is reproducible.
    """
    # TODO: Split the data using patient_id as the grouping variable.
    # Hint: Consider sklearn.model_selection.StratifiedGroupKFold.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = next(
        splitter.split(
            X=metadata,  
            y=metadata["target"], # hierdoor wordt de verdeling van de target-variabele in beide splits behouden
            groups=metadata["patient_id"], #hierdoor worden afbeeldingen van dezelfde patient niet in beide splits geplaatst    
        )
    ) #indexen van de train en val splits worden hier opgehaald

    train_df = metadata.iloc[train_idx].reset_index(drop=True)
    val_df = metadata.iloc[val_idx].reset_index(drop=True)


    # TODO: Check patient overlap and class distributions.
    # Geen patiënt in beide splits
    overlap = set(train_df["patient_id"]) & set(val_df["patient_id"])
    if overlap:
        raise ValueError(f"{len(overlap)} patients appear in both splits")

    # Beide klassen in beide splits
    train_classes = set(train_df["target"])
    val_classes = set(val_df["target"])     
    if not train_classes == val_classes == {0, 1}:
        raise ValueError(
            f"Both splits must contain both classes. "
            f"Train classes: {train_classes}, Val classes: {val_classes}"
        )   
    
    # Elke rij in precies één split
    if len(train_df) + len(val_df) != len(metadata):
        raise ValueError("Splits do not cover every input row exactly once")
    if len(set(train_idx) & set(val_idx)) > 0:
        raise ValueError("Some rows appear in both splits")


    print(f"Train: {len(train_df)} rows, {train_df['patient_id'].nunique()} patients, "
          f"{train_df['target'].sum()} positives ({train_df['target'].mean():.4%})")
    print(f"Val:   {len(val_df)} rows, {val_df['patient_id'].nunique()} patients, "
          f"{val_df['target'].sum()} positives ({val_df['target'].mean():.4%})")

    return train_df, val_df

    
    raise NotImplementedError("TODO: implement a patient-level split")
    


def build_transforms(image_size=224, training=True):
    """Return a transform mapping an RGB PIL image to a tensor [3, H, W]."""
    # TODO: Resize the image.
    # TODO: Apply augmentation only during training.
    # TODO: Convert to a tensor and normalize.
    raise NotImplementedError("TODO: define image transforms")


class ISICDataset(Dataset):
    """Load images from a competition HDF5 file.

    Each item must contain:
        image: float32 tensor with shape [3, H, W]
        isic_id: string

    Training items must also contain:
        target: scalar float32 tensor

    After batching, images have shape [B, 3, H, W] and targets have
    shape [B].
"""


def __init__(self, metadata, image_path, transform, training=True):
    self.metadata = metadata.reset_index(drop=True).copy()
    self.image_path = Path(image_path)
    self.transform = transform
    self.training = training


def __len__(self):
    return len(self.metadata)


def __getitem__(self, index):
    row = self.metadata.iloc[index]
    isic_id = row["isic_id"]

    # TODO: Open the HDF5 file using h5py.File.
    # TODO: Read the encoded image bytes using isic_id as the key.
    # Hint: Decode the bytes using io.BytesIO and PIL.Image.
    # TODO: Convert the image to RGB and apply self.transform.
    # TODO: Return a dictionary following the contract above.
    # Include target only when self.training is True.
    #
    # Use a context manager for the HDF5 file. Do not share an
    # open file handle between DataLoader workers.

    raise NotImplementedError(f"TODO: load image {isic_id}")
