from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

app = Flask(__name__)

# ---------------------------------------------------------
# HOME PAGE -> serves the frontend UI
# ---------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------
# API ENDPOINT TO RECEIVE CSV & RUN K-MEANS
# ---------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read CSV from the uploaded file
        df = pd.read_csv(file)

        # Make sure required columns exist
        expected_cols = ["title", "popularity", "vote_average", "vote_count"]
        missing_cols = [c for c in expected_cols if c not in df.columns]

        if missing_cols:
            return jsonify({
                "error": f"Missing required columns in CSV: {missing_cols}"
            }), 400

        # Use only needed columns
        df = df[expected_cols]

        # Handle missing values
        df = df.fillna(0)

        # Feature scaling
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(
            df[["popularity", "vote_average", "vote_count"]]
        )

        # K-Means Clustering
        k = 4  # you can change this
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        df["Cluster"] = kmeans.fit_predict(scaled_features)

        # Prepare data to send back to frontend
        # (limit to first 100 rows so it's not huge)
        df_preview = df.head(100)

        result = {
            "columns": df_preview.columns.tolist(),
            "rows": df_preview.values.tolist(),
            "cluster_count": int(k)
        }

        return jsonify(result), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # debug=True is helpful in development
    app.run(debug=True)
