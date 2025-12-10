import pandas as pd
import numpy as np
import math
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Set font (useful when plotting Chinese labels if present)
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 1. Data preprocessing module
# ============================================================================
def preprocess_data(df):
    """
    Data preprocessing function
    Args:
        df: original pandas DataFrame
    Returns:
        X: preprocessed feature matrix
        y: target variable (exam scores)
        feature_names: list of feature names
    """
    # Copy data to avoid modifying the original
    df_processed = df.copy()
    
    # Drop student ID (unique identifier, not useful for prediction)
    if 'student_id' in df_processed.columns:
        df_processed = df_processed.drop('student_id', axis=1)
    
    # Separate features and target
    if 'exam_score' not in df_processed.columns:
        raise ValueError("Dataset must contain 'exam_score' column as the target variable")

    y = df_processed['exam_score']
    X_features = df_processed.drop('exam_score', axis=1)
    
    # Identify categorical and continuous columns
    categorical_cols = X_features.select_dtypes(include=['object', 'category']).columns.tolist()
    continuous_cols = X_features.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # One-hot encode categorical variables
    X_encoded = pd.get_dummies(X_features, columns=categorical_cols, drop_first=True)
    feature_names = X_encoded.columns.tolist()

    # Standardize continuous variables (mean=0, std=1)
    for col in continuous_cols:
        if col in X_encoded.columns:  # Ensure column exists (may be transformed by get_dummies)
            mean_val = X_encoded[col].mean()
            std_val = X_encoded[col].std()
            if std_val > 0:  # avoid division by zero
                X_encoded[col] = (X_encoded[col] - mean_val) / std_val
    
    return X_encoded, y, feature_names


# ============================================================================
# 2. Decision tree regressor (base learner for Random Forest)
# ============================================================================
class DecisionTreeRegressor:
    """
    Decision tree regressor (manual implementation)
    Features: build regression trees with max depth and min samples split controls
    """
    def __init__(self, max_depth=None, min_samples_split=2, random_state=42):
        """
        Initialize DecisionTreeRegressor
        Args:
            max_depth: int or None, maximum tree depth
            min_samples_split: int, minimum samples required to split a node
            random_state: int, random seed
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.tree = None  # Store tree structure
        random.seed(random_state)
        np.random.seed(random_state)
    
    def _calculate_mse(self, y):
        """
        Calculate mean squared error (MSE)
        Args:
            y: array-like target values
        Returns:
            mse: mean squared error
        """
        if len(y) == 0:
            return 0.0
        mean_y = np.mean(y)
        return np.mean((y - mean_y) ** 2)
    
    def _calculate_weighted_mse(self, y_left, y_right):
        """
        Compute weighted MSE (considering left/right child sample sizes)
        Args:
            y_left: target values in left child
            y_right: target values in right child
        Returns:
            weighted_mse: weighted mean squared error
        """
        n_left = len(y_left)
        n_right = len(y_right)
        total_samples = n_left + n_right
        
        if total_samples == 0:
            return 0.0
        
        mse_left = self._calculate_mse(y_left)
        mse_right = self._calculate_mse(y_right)
        
        # Weighted MSE calculation
        weighted_mse = (n_left / total_samples) * mse_left + (n_right / total_samples) * mse_right
        return weighted_mse
    
    def _find_best_split(self, X, y):
        """
        Find the best split for the current node
        Args:
            X: feature matrix (DataFrame)
            y: target values (Series/array)
        Returns:
            best_feature_idx, best_threshold, best_mse
        """
        best_mse = float('inf')
        best_feature_idx = None
        best_threshold = None
        
        n_samples, n_features = X.shape
        
        # Iterate over all features
        for feature_idx in range(n_features):
            # Get all values for the current feature
            feature_values = X.iloc[:, feature_idx].values
            # Remove duplicates and sort to avoid redundant calculations
            unique_values = sorted(list(set(feature_values)))
            
            # Iterate possible split thresholds (midpoints between unique values)
            for i in range(1, len(unique_values)):
                threshold = (unique_values[i - 1] + unique_values[i]) / 2
                
                # Split samples
                left_mask = feature_values <= threshold
                right_mask = feature_values > threshold
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                # Skip if insufficient samples
                if len(y_left) < 1 or len(y_right) < 1:
                    continue
                
                # Calculate weighted MSE
                current_mse = self._calculate_weighted_mse(y_left, y_right)
                
                # Update best split point
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_feature_idx = feature_idx
                    best_threshold = threshold
        
        return best_feature_idx, best_threshold, best_mse
    
    def _build_tree(self, X, y, depth=0):
        """
        Recursively build the decision tree
        Args:
            X: feature matrix
            y: target values
            depth: current depth
        Returns:
            tree structure as a dict
        """
        n_samples, n_features = X.shape
        y_mean = np.mean(y)
        
        # Termination conditions (create leaf)
        if (self.max_depth is not None and depth >= self.max_depth) or            (n_samples < self.min_samples_split) or            (len(set(y)) == 1):  # All sample target values are identical
            return {
                'value': y_mean,
                'is_leaf': True,
                'sample_count': n_samples,
                'depth': depth
            }
        
    # Find best split
        best_feature_idx, best_threshold, best_mse = self._find_best_split(X, y)
        
        # If no valid split found (e.g. all feature values identical)
        if best_feature_idx is None:
            return {
                'value': y_mean,
                'is_leaf': True,
                'sample_count': n_samples,
                'depth': depth
            }
        
        # Split samples using the best split
        feature_values = X.iloc[:, best_feature_idx].values
        left_mask = feature_values <= best_threshold
        right_mask = feature_values > best_threshold

        X_left = X[left_mask]
        y_left = y[left_mask]
        X_right = X[right_mask]
        y_right = y[right_mask]

        # Recursively build left and right subtrees
        left_subtree = self._build_tree(X_left, y_left, depth + 1)
        right_subtree = self._build_tree(X_right, y_right, depth + 1)
        
        # Return internal node
        return {
            'feature_idx': best_feature_idx,
            'threshold': best_threshold,
            'left': left_subtree,
            'right': right_subtree,
            'is_leaf': False,
            'mse': best_mse,
            'sample_count': n_samples,
            'depth': depth
        }
    
    def fit(self, X, y):
        """
        Fit the decision tree to data
        Args:
            X: pandas DataFrame of features
            y: Series or array of targets
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")
        
        # Build the tree
        self.tree = self._build_tree(X, y)
        print(f"Decision tree training complete, tree depth: {self.get_tree_depth()}")
    
    def _predict_sample(self, x, tree):
        """
        Predict a single sample using the tree
        Args:
            x: single-sample feature vector
            tree: tree structure
        Returns:
            prediction value
        """
        if tree['is_leaf']:
            return tree['value']
        
    # Decide whether to traverse left or right child based on feature value
        feature_value = x[tree['feature_idx']]
        if feature_value <= tree['threshold']:
            return self._predict_sample(x, tree['left'])
        else:
            return self._predict_sample(x, tree['right'])
    
    def predict(self, X):
        """
        Predict multiple samples
        Args:
            X: pandas DataFrame of features
        Returns:
            numpy array of predictions
        """
        if self.tree is None:
            raise ValueError("Decision tree has not been trained. Call fit() first.")
        
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        
        predictions = []
        for _, x in X.iterrows():
            pred = self._predict_sample(x.values, self.tree)
            predictions.append(pred)
        
        return np.array(predictions)
    
    def get_tree_depth(self):
        """
        Get the maximum depth of the tree
        Returns:
            depth (int)
        """
        def _get_depth(tree):
            if tree['is_leaf']:
                return tree['depth']
            left_depth = _get_depth(tree['left'])
            right_depth = _get_depth(tree['right'])
            return max(left_depth, right_depth)
        
        if self.tree is None:
            return 0
        return _get_depth(self.tree)
    
    def print_tree(self, max_depth=10):
        """
        Print the tree structure for debugging
        Args:
            max_depth: maximum depth to print
        """
        if self.tree is None:
            print("Decision tree not yet trained")
            return
        
        def _print_node(tree, prefix="", is_left=True):
            if tree['is_leaf']:
                print(f"{prefix}{'└── ' if not is_left else '├── '}Leaf node: value={tree['value']:.2f}, samples={tree['sample_count']}")
                return
            
            # Only print nodes up to the specified depth
            if tree['depth'] >= max_depth:
                print(f"{prefix}{'└── ' if not is_left else '├── '}Internal node: feature{tree['feature_idx']}, threshold{tree['threshold']:.2f} (depth limit reached)")
                return

            print(f"{prefix}{'└── ' if not is_left else '├── '}Internal node: feature{tree['feature_idx']} ≤ {tree['threshold']:.2f}, MSE={tree['mse']:.2f}, samples={tree['sample_count']}")
            
            # Recursively print child nodes
            new_prefix = prefix + ("    " if not is_left else "│   ")
            _print_node(tree['left'], new_prefix, is_left=True)
            _print_node(tree['right'], new_prefix, is_left=False)

        print("Decision tree structure:")
        _print_node(self.tree, prefix="", is_left=False)


# ============================================================================
# 3. Random Forest regressor implementation
# ============================================================================
class RandomForestRegressor:
    """
    Random Forest regressor (manual implementation)
    Features: ensemble of decision trees using bootstrap sampling and random feature selection
    """
    def __init__(self, n_estimators=10, max_depth=None, min_samples_split=2, 
                 max_features='sqrt', random_state=42):
        """
        Initialize RandomForestRegressor
        Args:
            n_estimators: int, number of trees
            max_depth: int or None, maximum depth for each tree
            min_samples_split: int, minimum samples required to split a node
            max_features: 'sqrt'|'log2'|int, number of features to consider at each split
            random_state: int, random seed
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []  # store trained decision trees
        self.feature_indices_list = []  # record feature indices used by each tree
        self.feature_names = None  # list of feature names
        random.seed(random_state)
        np.random.seed(random_state)
    
    def _bootstrap_sample(self, X, y):
        """
        Generate a bootstrap sample (with replacement)
        Args:
            X: feature matrix (DataFrame)
            y: target values (Series)
        Returns:
            X_sample, y_sample, sample_indices, out_of_bag_indices
        """
        n_samples = X.shape[0]
        # sampling with replacement
        sample_indices = np.random.choice(n_samples, n_samples, replace=True)
        # samples not selected (out-of-bag)
        out_of_bag_indices = np.setdiff1d(np.arange(n_samples), sample_indices)
        
        X_sample = X.iloc[sample_indices]
        y_sample = y.iloc[sample_indices]
        
        return X_sample, y_sample, sample_indices, out_of_bag_indices
    
    def _select_features(self, n_total_features):
        """
        Randomly select features for a tree
        Args:
            n_total_features: total number of features
        Returns:
            feature_indices: list of selected feature indices
        """
        if isinstance(self.max_features, str):
            if self.max_features == 'sqrt':
                n_selected_features = int(np.sqrt(n_total_features))
            elif self.max_features == 'log2':
                n_selected_features = int(np.log2(n_total_features)) if n_total_features > 1 else 1
            else:  # 'auto' or other
                n_selected_features = n_total_features
        elif isinstance(self.max_features, int):
            n_selected_features = min(self.max_features, n_total_features)
        else:
            n_selected_features = n_total_features
        
        # Ensure at least one feature is selected
        n_selected_features = max(1, n_selected_features)
        
        # Randomly sample feature indices
        feature_indices = random.sample(range(n_total_features), n_selected_features)
        return sorted(feature_indices)  # sort for consistent downstream handling
    
    def fit(self, X, y, feature_names=None):
        """
        Train the Random Forest
        Args:
            X: feature matrix (DataFrame)
            y: target values (Series)
            feature_names: optional list of feature names
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
        
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")
        
        # Save feature names
        if feature_names is None:
            self.feature_names = X.columns.tolist()
        else:
            self.feature_names = feature_names
        
        n_total_features = X.shape[1]
        print(f"Starting Random Forest training: {self.n_estimators} trees, total features: {n_total_features}")
        
        for tree_idx in range(self.n_estimators):
            # 1. Generate bootstrap sample
            X_sample, y_sample, _, _ = self._bootstrap_sample(X, y)
            
            # 2. Randomly select features
            feature_indices = self._select_features(n_total_features)
            self.feature_indices_list.append(feature_indices)
            
            # 3. Train a single decision tree
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state + tree_idx  # each tree uses a different random seed
            )
            
            # Train the tree using the selected features
            X_sample_selected = X_sample.iloc[:, feature_indices]
            tree.fit(X_sample_selected, y_sample)
            
            # 4. Save the trained tree
            self.trees.append(tree)
            
            # Print training progress
            if (tree_idx + 1) % 5 == 0 or tree_idx + 1 == self.n_estimators:
                avg_depth = np.mean([t.get_tree_depth() for t in self.trees])
                print(f"Trained {tree_idx + 1}/{self.n_estimators} trees, average tree depth: {avg_depth:.1f}")
        
        print("Random Forest training complete!")
    
    def predict(self, X):
        """
        Predict using the trained Random Forest
        Args:
            X: feature matrix (DataFrame)
        Returns:
            predictions: numpy array of predicted values
        """
        if not self.trees:
            raise ValueError("Random Forest has not been trained. Call fit() first.")
        
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        
        if X.shape[1] != len(self.feature_names):
            raise ValueError(f"Input feature count mismatch: expected {len(self.feature_names)} features")
        
        # Predictions from each tree
        tree_predictions = []
        for i, tree in enumerate(self.trees):
            # Features selected when training with the corresponding tree
            feature_indices = self.feature_indices_list[i]
            X_selected = X.iloc[:, feature_indices]
            tree_pred = tree.predict(X_selected)
            tree_predictions.append(tree_pred)
        
        # Average predictions across all trees (regression)
        tree_predictions = np.array(tree_predictions)
        return np.mean(tree_predictions, axis=0)
    
    def calculate_feature_importance(self):
        """
        Calculate feature importance
        Returns:
            importance_df: DataFrame containing feature names and importance scores
        """
        if not self.trees or self.feature_names is None:
            raise ValueError("Please train the model first (call fit()).")
        
        n_features = len(self.feature_names)
        feature_importance = np.zeros(n_features)
        
        # Iterate over each tree to compute feature importance
        for i, tree in enumerate(self.trees):
            # Get feature indices used by the current tree
            tree_feature_indices = self.feature_indices_list[i]
            
            # Recursively compute feature importance for a single tree
            def tree_importance_recursive(node, importance, depth=0):
                if not node['is_leaf']:
                    # Feature importance based on reduction in MSE, weighted by depth
                    feature_idx_in_tree = node['feature_idx']
                    feature_idx_global = tree_feature_indices[feature_idx_in_tree]

                    # Depth weight: features closer to root have higher weight
                    depth_weight = 1 / (depth + 1)
                    importance[feature_idx_global] += node['mse'] * depth_weight

                    # Recurse into children
                    tree_importance_recursive(node['left'], importance, depth + 1)
                    tree_importance_recursive(node['right'], importance, depth + 1)
            
            # Compute this tree's feature importance
            tree_importance_recursive(tree.tree, feature_importance)
        
        # Normalize feature importance so total sums to 1
        total_importance = np.sum(feature_importance)
        if total_importance > 0:
            feature_importance = feature_importance / total_importance
        
        # Create feature importance DataFrame and sort
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        
        return importance_df
    
    def evaluate(self, X, y):
        """
        Evaluate model performance
        Args:
            X: feature matrix
            y: true target values
        Returns:
            metrics: dict with MSE, RMSE, R^2
        """
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
        
        # Prediction
        y_pred = self.predict(X)
        
        # Calculate evaluation metrics
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y, y_pred)
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'R²': r2
        }
        
        # Print evaluation results
        print("\nModel performance evaluation:")
        print("-" * 40)
        print(f"Mean Squared Error (MSE): {mse:.4f}")
        print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        print(f"Coefficient of Determination (R²): {r2:.4f}")
        print("-" * 40)
        
        return metrics


# ==============================================================================
# 4. Visualization utilities
# ==============================================================================
def plot_analysis_results(model, X_test, y_test, feature_importance_df=None, save_path=None):
    """
    Plot a set of analysis charts
    Args:
        model: trained Random Forest model
        X_test: test set features
        y_test: test set target values
        feature_importance_df: DataFrame of feature importances
        save_path: path to save the figure (None to skip saving)
    """
    # Calculate predicted results
    y_pred = model.predict(X_test)
    errors = y_test - y_pred
    
    # Create a 2x2 subplot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Random Forest Exam Score Prediction Model Analysis Report', fontsize=16, fontweight='bold')
    
    # Color scheme
    primary_color = '#2E86AB'
    secondary_color = '#A23B72'
    accent_color = '#F18F01'
    light_color = '#C73E1D'
    
    # 1. Actual vs Predicted scatter plot (top-left)
    ax1 = axes[0, 0]
    # Randomly sample up to 1000 points to reduce overplotting
    sample_size = min(1000, len(y_test))
    sample_idx = np.random.choice(len(y_test), sample_size, replace=False)
    y_test_sample = y_test.iloc[sample_idx]
    y_pred_sample = y_pred[sample_idx]
    
    ax1.scatter(y_test_sample, y_pred_sample, alpha=0.6, color=primary_color, s=30)
    # Add diagonal (perfect prediction) line
    min_val = min(y_test_sample.min(), y_pred_sample.min())
    max_val = max(y_test_sample.max(), y_pred_sample.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction line')
    
    # Calculate R² and RMSE
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    ax1.set_xlabel('Actual Exam Score', fontsize=12)
    ax1.set_ylabel('Predicted Exam Score', fontsize=12)
    ax1.set_title(f'Test set: Actual vs Predicted\n(R² = {r2:.4f}, RMSE = {rmse:.2f})', 
                  fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Feature importance bar chart (top-right)
    ax2 = axes[0, 1]
    if feature_importance_df is not None:
        # Take top 10 most important features
        top_features = feature_importance_df.head(10)
        bars = ax2.barh(range(len(top_features)), top_features['importance'], 
                       color=secondary_color, alpha=0.8)
        ax2.set_yticks(range(len(top_features)))
        ax2.set_yticklabels(top_features['feature'], fontsize=10)
        ax2.set_xlabel('Feature Importance', fontsize=12)
        ax2.set_title('Top 10 Important Features', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')

        # Add numeric labels to bars
        for i, (bar, val) in enumerate(zip(bars, top_features['importance'])):
            ax2.text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=9)
    else:
        ax2.text(0.5, 0.5, 'Feature importance data not provided', ha='center', va='center', 
                transform=ax2.transAxes, fontsize=12)
        ax2.set_title('Feature Importance', fontsize=14, fontweight='bold')
    
    # 3. Prediction error distribution histogram (bottom-left)
    ax3 = axes[1, 0]
    ax3.hist(errors, bins=50, color=accent_color, alpha=0.7, edgecolor='black', linewidth=0.5)
    ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero error line')
    ax3.set_xlabel('Prediction Error (Actual - Predicted)', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title(f'Prediction Error Distribution\n(Mean = {errors.mean():.2f}, Std = {errors.std():.2f})', 
                  fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Model performance metrics (bottom-right)
    ax4 = axes[1, 1]
    # If training set metrics are available they can be added for comparison
    metrics = ['MSE', 'RMSE', 'R²']
    test_values = [
        mean_squared_error(y_test, y_pred),
        np.sqrt(mean_squared_error(y_test, y_pred)),
        r2_score(y_test, y_pred)
    ]
    
    x = np.arange(len(metrics))
    width = 0.6
    
    bars = ax4.bar(x, test_values, width, label='Test set', color=light_color, alpha=0.8)
    ax4.set_xlabel('Metrics', fontsize=12)
    ax4.set_ylabel('Metric Value', fontsize=12)
    ax4.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add numeric labels on top of the bars
    for bar, val in zip(bars, test_values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Analysis chart saved to: {save_path}")
    
    plt.show()


# ==============================================================================
# 5. Main function (example usage)
# ==============================================================================
def main(data_path, test_size=0.2, random_state=42):
    """
    Main function: full model training and evaluation pipeline
    Args:
        data_path: path to CSV data file
        test_size: proportion of test set
        random_state: random seed
    """
    print("=" * 80)
    print("Random Forest Exam Score Prediction - Full Pipeline")
    print("=" * 80)
    
    # 1. Read data
    print("\n1. Read data...")
    try:
        df = pd.read_csv(data_path)
        print(f"Data loaded successfully, dataset shape: {df.shape}")
        print(f"Column names: {df.columns.tolist()}")
    except Exception as e:
        print(f"Failed to read data: {e}")
        return
    
    # 2. Data preprocessing
    print("\n2. Data preprocessing...")
    try:
        X, y, feature_names = preprocess_data(df)
        print(f"Preprocessing complete, number of features: {X.shape[1]}")
        print(f"Target range: {y.min():.2f} - {y.max():.2f}")
    except Exception as e:
        print(f"Data preprocessing failed: {e}")
        return
    
    # 3. Split train/test sets
    print("\n3. Split train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # 4. Initialize and train Random Forest
    print("\n4. Train Random Forest model...")
    rf_model = RandomForestRegressor(
        n_estimators=10,          # Number of trees
        max_depth=8,              # Max depth of each tree
        min_samples_split=20,     # Min samples to split a node
        max_features='sqrt',      # Feature selection strategy
        random_state=random_state
    )
    
    rf_model.fit(X_train, y_train, feature_names=feature_names)
    
    # 5. Model evaluation
    print("\n5. Model evaluation...")
    test_metrics = rf_model.evaluate(X_test, y_test)
    
    # 6. Feature importance analysis
    print("\n6. Feature importance analysis...")
    feature_importance_df = rf_model.calculate_feature_importance()
    print("\nTop 15 most important features:")
    print(feature_importance_df.head(15).to_string(index=True))
    
    # 7. Plot analysis charts
    print("\n7. Generating analysis charts...")
    plot_analysis_results(
        model=rf_model,
        X_test=X_test,
        y_test=y_test,
        feature_importance_df=feature_importance_df,
        save_path='random_forest_analysis.png'
    )
    
    print("\n" + "=" * 80)
    print("Full pipeline execution complete!")
    print("=" * 80)
    
    return rf_model, feature_importance_df, test_metrics, X_test, y_test


# ==============================================================================
# Run example (when script is executed directly)
# ==============================================================================
if __name__ == "__main__":
    # Example: using exam score data
    # Replace the data path with your actual data path
    DATA_PATH = "Exam_Score_Prediction.csv"
    
    try:
        # Run full pipeline
        model, feature_importance, metrics, X_test, y_test = main(
            data_path=DATA_PATH,
            test_size=0.2,
            random_state=42
        )
        
        # Example prediction
        print("\nExample prediction:")
        # take first 5 test samples for prediction
        sample_X = X_test.head(5)
        sample_y_true = y_test.head(5)
        sample_y_pred = model.predict(sample_X)

        prediction_df = pd.DataFrame({
            'Sample Index': sample_X.index,
            'Actual Score': sample_y_true.values,
            'Predicted Score': sample_y_pred,
            'Prediction Error': sample_y_true.values - sample_y_pred
        })

        print(prediction_df.to_string(index=False))

    except Exception as e:
        print(f"Program error: {e}")
