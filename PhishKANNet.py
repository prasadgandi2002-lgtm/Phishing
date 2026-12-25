import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from pytorch_tabnet.tab_model import (
    TabNetClassifier,
    TabNetRegressor
)

from tqdm.auto import tqdm


# ==========================================
# KOLMOGOROV-ARNOLD LAYER
# ==========================================

class KANLayer(nn.Module):

    def __init__(self, input_dim, output_dim, grid_size=8):

        super().__init__()

        self.base = nn.Linear(input_dim, output_dim)

        self.register_buffer(
            "grid",
            torch.linspace(-3, 3, grid_size)
        )

        self.spline_weights = nn.Parameter(
            torch.randn(
                input_dim,
                grid_size,
                output_dim
            ) * 0.01
        )

    def forward(self, x):

        spacing = self.grid[1] - self.grid[0]

        basis = torch.relu(
            1 - torch.abs(
                x.unsqueeze(-1) - self.grid
            ) / spacing
        )

        spline_output = torch.einsum(
            "big,igo->bo",
            basis,
            self.spline_weights
        )

        return self.base(
            torch.nn.functional.silu(x)
        ) + spline_output


# ==========================================
# KAN NETWORK
# ==========================================

class KANNetwork(nn.Module):

    def __init__(self, input_dim, output_dim):

        super().__init__()

        self.network = nn.Sequential(
            KANLayer(input_dim, 32),
            KANLayer(32, 16),
            KANLayer(16, output_dim)
        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# PROPOSED TABNET + KAN MODEL
# ==========================================

class PhishKANNet:

    def __init__(
        self,
        task="classification",
        epochs=30,
        batch_size=1024,
        random_state=42
    ):

        if task not in ["classification", "regression"]:

            raise ValueError("Invalid task.")

        self.task = task
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.feature_scaler = StandardScaler()

        self.loss_history = []

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    # ======================================
    # CPU / GPU DEVICE MANAGEMENT
    # ======================================

    def move_to_device(self, device="cpu"):

        device = torch.device(device)

        # Move network parameters and buffers

        self.tabnet.network.to(device)
        self.kan.to(device)

        # Move additional TabNet tensors

        for module in self.tabnet.network.modules():

            for name, value in vars(module).items():

                if isinstance(value, torch.Tensor):

                    setattr(
                        module,
                        name,
                        value.to(device)
                    )

        # Move tensors stored in TabNet object

        for name, value in vars(self.tabnet).items():

            if isinstance(value, torch.Tensor):

                setattr(
                    self.tabnet,
                    name,
                    value.to(device)
                )

        self.tabnet.device = device
        self.tabnet.device_name = str(device)

        self.device = str(device)

        self.tabnet.network.eval()
        self.kan.eval()

        return self

    # ======================================
    # TABNET FEATURE EXTRACTION
    # ======================================

    def extract_features(self, X):

        X = np.asarray(X, dtype=np.float32)

        network = self.tabnet.network

        network.eval()

        device = next(
            network.parameters()
        ).device

        features = []

        with torch.no_grad():

            for start in range(
                0, len(X), self.batch_size
            ):

                batch = torch.tensor(
                    X[start:start + self.batch_size],
                    dtype=torch.float32,
                    device=device
                )

                steps, _ = network.tabnet.encoder(
                    batch
                )

                representation = torch.stack(
                    steps,
                    dim=0
                ).sum(dim=0)

                features.append(
                    representation.cpu().numpy()
                )

        return np.concatenate(
            features,
            axis=0
        )

    # ======================================
    # MODEL TRAINING
    # ======================================

    def fit(self, X, y):

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(
                self.random_state
            )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.loss_history = []

        print(f"Training Device: {self.device}")

        X = self.scaler.fit_transform(
            np.asarray(X)
        ).astype(np.float32)

        y = np.asarray(y).ravel()

        self.n_features_in_ = X.shape[1]

        parameters = {
            "n_d": 32,
            "n_a": 32,
            "n_steps": 3,
            "gamma": 1.5,
            "seed": self.random_state,
            "device_name": self.device,
            "verbose": 1
        }

        print("\nTraining TabNet Feature Extractor...")

        # CLASSIFICATION

        if self.task == "classification":

            self.classes_, encoded_y = np.unique(
                y,
                return_inverse=True
            )

            output_dim = len(self.classes_)

            self.tabnet = TabNetClassifier(
                **parameters
            )

            self.tabnet.fit(
                X_train=X,
                y_train=encoded_y,
                max_epochs=20,
                patience=0,
                batch_size=self.batch_size,
                virtual_batch_size=128,
                num_workers=0,
                drop_last=False
            )

        # REGRESSION

        else:

            output_dim = 1

            self.tabnet = TabNetRegressor(
                **parameters
            )

            self.tabnet.fit(
                X_train=X,
                y_train=y.reshape(-1, 1).astype(
                    np.float32
                ),
                max_epochs=20,
                patience=0,
                batch_size=self.batch_size,
                virtual_batch_size=128,
                num_workers=0,
                drop_last=False
            )

        # TABNET DEEP FEATURES

        print("\nExtracting TabNet Deep Features...")

        features = self.extract_features(X)

        features = self.feature_scaler.fit_transform(
            features
        ).astype(np.float32)

        # INITIALIZE KAN NETWORK

        self.kan = KANNetwork(
            features.shape[1],
            output_dim
        ).to(self.device)

        X_tensor = torch.tensor(
            features,
            dtype=torch.float32
        )

        if self.task == "classification":

            y_tensor = torch.tensor(
                encoded_y,
                dtype=torch.long
            )

            criterion = nn.CrossEntropyLoss()

        else:

            y_tensor = torch.tensor(
                y.reshape(-1, 1),
                dtype=torch.float32
            )

            criterion = nn.MSELoss()

        loader = DataLoader(
            TensorDataset(
                X_tensor,
                y_tensor
            ),
            batch_size=self.batch_size,
            shuffle=True
        )

        optimizer = torch.optim.AdamW(
            self.kan.parameters(),
            lr=0.001
        )

        # KAN TRAINING

        print("\nTraining Kolmogorov-Arnold Network...")

        progress = tqdm(
            range(self.epochs),
            desc="KAN Training"
        )

        for epoch in progress:

            self.kan.train()

            total_loss = 0.0

            for xb, yb in loader:

                xb = xb.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()

                predictions = self.kan(xb)

                loss = criterion(
                    predictions,
                    yb
                )

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(xb)

            epoch_loss = (
                total_loss / len(X_tensor)
            )

            self.loss_history.append(
                epoch_loss
            )

            progress.set_postfix(
                loss=f"{epoch_loss:.6f}"
            )

        # ==================================
        # CORRECTED DEVICE MANAGEMENT
        # ==================================

        self.move_to_device("cpu")

        print("\nModel training completed.")
        print("Networks and attention tensors moved to CPU.")

        return self

    # ======================================
    # INTERNAL PREDICTION FUNCTION
    # ======================================

    def forward_prediction(self, X):

        X = self.scaler.transform(
            np.asarray(X)
        ).astype(np.float32)

        features = self.extract_features(X)

        features = self.feature_scaler.transform(
            features
        ).astype(np.float32)

        self.kan.eval()

        device = next(
            self.kan.parameters()
        ).device

        outputs = []

        with torch.no_grad():

            for start in range(
                0, len(features), self.batch_size
            ):

                batch = torch.tensor(
                    features[start:start + self.batch_size],
                    dtype=torch.float32,
                    device=device
                )

                outputs.append(
                    self.kan(batch).cpu()
                )

        return torch.cat(
            outputs,
            dim=0
        )

    # ======================================
    # CLASSIFICATION PROBABILITIES
    # ======================================

    def predict_proba(self, X):

        if self.task != "classification":

            raise ValueError(
                "Probabilities are only for classification."
            )

        outputs = self.forward_prediction(X)

        return torch.softmax(
            outputs,
            dim=1
        ).numpy()

    # ======================================
    # FINAL PREDICTION
    # ======================================

    def predict(self, X):

        outputs = self.forward_prediction(X)

        if self.task == "classification":

            indices = torch.argmax(
                outputs,
                dim=1
            ).numpy()

            return self.classes_[indices]

        else:

            return outputs.numpy().ravel()