import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from matplotlib.colors import ListedColormap

def main():
    df = sns.load_dataset("iris")
    X = df.drop("species", axis=1)
    y = df["species"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    k_values = range(1, 11)
    accuracies = []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        accuracies.append(accuracy_score(y_test, y_pred))
    plt.plot(k_values, accuracies, marker='o')
    plt.title("KNN Accuracy vs K")
    plt.xlabel("K value")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.show()
    best_k = k_values[np.argmax(accuracies)]
    knn_best = KNeighborsClassifier(n_neighbors=best_k)
    knn_best.fit(X_train, y_train)
    y_pred_best = knn_best.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best, labels=knn_best.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=knn_best.classes_)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix (K={best_k})")
    plt.show()
    print(f"Best K: {best_k}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_best):.2f}")
    X_two = df[['sepal_length', 'sepal_width']].values
    y_two = df['species']
    X_two_scaled = scaler.fit_transform(X_two)
    knn_two = KNeighborsClassifier(n_neighbors=best_k)
    knn_two.fit(X_two_scaled, y_two)
    x_min, x_max = X_two_scaled[:, 0].min() - 1, X_two_scaled[:, 0].max() + 1
    y_min, y_max = X_two_scaled[:, 1].min() - 1, X_two_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    Z = knn_two.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = np.array([list(knn_two.classes_).index(label) for label in Z])
    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(8,6))
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.4)
    plt.scatter(X_two_scaled[:, 0], X_two_scaled[:, 1],
                c=[list(knn_two.classes_).index(label) for label in y_two],
                cmap=cmap_bold, edgecolor='k', s=40)
    plt.title(f"KNN Decision Boundary (K={best_k}) - Sepal Features")
    plt.xlabel("Sepal length (scaled)")
    plt.ylabel("Sepal width (scaled)")
    plt.show()

if __name__ == "__main__":
    main()
