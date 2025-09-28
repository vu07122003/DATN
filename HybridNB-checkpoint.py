import numpy as np
import pandas as pd

class HybridNB:
    def __init__(self, multinomial_indices=None):
        """
        Khởi tạo mô hình Hybrid Naive Bayes.
        Tham số:
            multinomial_indices (list): Danh sách index của các cột cần dùng MultinomialNB.
        """
        self.multinomial_indices = multinomial_indices
        self.gaussian_indices = None # Danh sách các index của cột dùng GaussianNB
        self.class_probs = {} # Xác suất tiên nghiệm
        self.multinomial_probs = {} # Xác suất có điều kiện của multinomial
        self.gaussian_params = {} # Chứa các giá trị trung bình và độ lệch chuẩn của từng cột cần tính theo gaussian

    def fit(self, X, y):
        """
        Huấn luyện mô hình.
        
        Tham số:
            X (numpy.ndarray): Ma trận đặc trưng (n_samples x n_features).
            y (numpy.ndarray): Vector nhãn (n_samples,).
        """
        # Kiểm tra kiểu dữ liệu của X và y
        if isinstance(X, pd.DataFrame):  # Nếu X là Pandas DataFrame
            self.X = X.values  # Chuyển DataFrame thành NumPy array để dễ xử lý
            self.columns = X.columns
        else:
            self.X = X  # Nếu X là NumPy array, trực tiếp sử dụng
        
        if isinstance(y, pd.Series):  # Nếu y là Pandas Series, chuyển thành NumPy array
            self.y = y.values
        else:
            self.y = y  # Nếu y là NumPy array, trực tiếp sử dụng
        self.gaussian_indices = [i for i in range(X.shape[1]) if i not in self.multinomial_indices] # Lấy ra danh sách các cột dùng Gaussian
        self.class_probs = {cls: np.mean(y == cls) for cls in np.unique(y)} # Tính xác suất tiên nghiệm của mỗi lớp

        # MultinomialNB
        self.multinomial_probs = {}
        for feature_idx in self.multinomial_indices: # Lặp qua từng index của cột cần tính theo multinomial
            self.multinomial_probs[feature_idx] = {}
            feature_values = np.unique(self.X[:, feature_idx]) # Lấy ra các giá trị duy nhất của cột đang xét
            for cls in self.class_probs: # Lặp qua từng lớp
                cls_indices = y == cls # Tìm các dòng có lớp bằng lớp đang xét
                cls_counts = np.sum(cls_indices) # Tính số các giá trị bằng giá trị đang xét
                self.multinomial_probs[feature_idx][cls] = {
                    val: (np.sum((self.X[cls_indices, feature_idx] == val)) + 1) / (cls_counts + len(feature_values))
                    for val in feature_values
                } # Tính xác suất theo lapalace để tránh xác suất = 0

        # GaussianNB
        self.gaussian_params = {}
        for feature_idx in self.gaussian_indices: # Lặp qua từng index của cột cần tính theo gaussian 
            self.gaussian_params[feature_idx] = {}
            for cls in self.class_probs: # Lặp qua từng lớp
                cls_indices = y == cls # Tìm các dòng có lớp bằng lớp đang xét
                self.gaussian_params[feature_idx][cls] = {
                    "mean": np.mean(self.X[cls_indices, feature_idx]),
                    "std": np.std(self.X[cls_indices, feature_idx]) + 1e-6  # Thêm smoothing để tránh std = 0
                }

    def predict(self, X):
        """
        Dự đoán lớp cho dữ liệu đầu vào.
        
        Tham số:
            X: Ma trận đặc trưng (n_samples x n_features).
        
        Trả về: Dự đoán lớp cho từng sample.
        """
        if isinstance(X, pd.DataFrame):  # Nếu X là Pandas DataFrame
            X = X.values  # Chuyển DataFrame thành NumPy array để dễ xử lý
        predictions = []
        for x in X:
            class_scores =  {}
            for cls in self.class_probs:
                # Xác suất tiên nghiệm
                class_scores[cls] = self.class_probs[cls]
                
                # MultinomialNB
                for feature_idx in self.multinomial_indices:
                    val = x[feature_idx] # Lấy ra giá trị ở cột đang xét của mẫu cần dự đoán
                    class_scores[cls] *= self.multinomial_probs[feature_idx][cls].get(val, 1e-6) # Nhân xác suất tiên nghiệm với giá trị xác suất có điều kiện
                
                # GaussianNB
                for feature_idx in self.gaussian_indices:
                    val = x[feature_idx]
                    mean = self.gaussian_params[feature_idx][cls]["mean"] # lấy ra trung bình có điều kiện của cột đang xét
                    std = self.gaussian_params[feature_idx][cls]["std"] # Lấy ra độ lệch chuẩn có điều kiện của cột đang xét
                    class_scores[cls] *= (1 / (np.sqrt(2 * np.pi) * std)) * np.exp(-((val - mean) ** 2) / (2 * std ** 2))
            
            predictions.append(max(class_scores, key=class_scores.get))
        return np.array(predictions)
    def score(self, X, y):
        """
        Hàm tính độ chính xác của mô hình bằng cách so sánh dự đoán và giá trị thực tế.
        """
        predictions = self.predict(X)
        accuracy = np.mean(np.array(predictions) == y)
        return accuracy