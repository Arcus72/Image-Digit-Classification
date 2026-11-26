import argparse
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import mlflow


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="train_mnist.csv")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--num_conv_layers", type=int, default=2)
    parser.add_argument("--filters", type=int, default=32)
    parser.add_argument("--kernel_size", type=int, default=3)
    parser.add_argument("--conv_dropout", type=float, default=0.2)
    parser.add_argument("--dense_units", type=int, default=128)
    parser.add_argument("--dense_dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--optimizer", type=str, default="adam")
    return parser.parse_args()

# You can view model description, accuracy and best parameters in data/main_analysis.ipynb
def main():
    args = parse_args()

    with mlflow.start_run():
        mlflow.tensorflow.autolog(log_models=False)

        data_path = args.data_path if hasattr(args, "data_path") and args.data_path and os.path.exists(args.data_path) else "train_mnist.csv"
        if not os.path.exists(data_path) and os.path.exists("data/train_mnist.csv"):
            data_path = "data/train_mnist.csv"

        df = pd.read_csv(data_path)
        processed_images = []
        labels = []
        columns = df.columns
        for index, row in df.iterrows():
            size = 28
            image = []
            label = row["label"]
            for i in range(size):
                image_row = []
                for j in range(size):
                    image_row.append(0)
                image.append(image_row)

            for column in columns:
                splited_column = column.split("x")
                if not len(splited_column) == 2:
                    continue
                x = int(splited_column[0]) - 1
                y = int(splited_column[1]) - 1
                image[x][y] = row[column]

            labels.append(label)
            processed_images.append(image)

        X = np.array(processed_images, dtype="float32") / 255.0
        X = np.expand_dims(X, axis=-1)
        y = np.array(labels)

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.15, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

        model = keras.Sequential([keras.Input(shape=(28, 28, 1))])
        for _ in range(args.num_conv_layers):
            model.add(layers.Conv2D(
                filters=args.filters,
                kernel_size=args.kernel_size,
                padding="same"
            ))
            model.add(layers.BatchNormalization())
            model.add(layers.Activation("relu"))
            model.add(layers.MaxPooling2D(pool_size=2))
            model.add(layers.Dropout(args.conv_dropout))

        model.add(layers.Flatten())
        model.add(layers.Dense(args.dense_units, activation="relu"))
        model.add(layers.Dropout(args.dense_dropout))
        model.add(layers.Dense(10, activation="softmax"))

        if args.optimizer == "sgd":
            opt = keras.optimizers.SGD(learning_rate=args.lr)
        else:
            opt = keras.optimizers.Adam(learning_rate=args.lr)

        model.compile(
            optimizer=opt,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        history = model.fit(
            X_train, y_train,
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_data=(X_val, y_val),
            callbacks=[early_stop],
            verbose=2
        )

        best_val_acc = max(history.history.get("val_accuracy", [0.0]))
        mlflow.log_metric("best_val_accuracy", float(best_val_acc))

        os.makedirs(args.output_dir, exist_ok=True)
        model.save(os.path.join(args.output_dir, "saved_model.keras"))

        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        mlflow.log_metric("test_loss", float(test_loss))
        mlflow.log_metric("test_accuracy", float(test_acc))

        y_pred = np.argmax(model.predict(X_test), axis=1)

        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(confusion_matrix=cm).plot(cmap="Blues")
        cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
        plt.savefig(cm_path)
        mlflow.log_artifact(cm_path)


if __name__ == "__main__":
    main()
