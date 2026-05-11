from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json, os

app = Flask(__name__)

# ===============================
# 1. Load Model
# ===============================
model = load_model("batik_densenetbali.keras")

# ===============================
# 2. Load Mapping Class
# ===============================
with open("class_indices.json", "r") as f:
	class_indices = json.load(f)

# Balik mapping index -> label
class_labels = {v: k for k, v in class_indices.items()}

# ===============================
# 3. Deskripsi Motif Batik
# ===============================
batik_descriptions = {
	"Batik_Buketan": "Motif buketan terinspirasi dari bunga-bunga yang dirangkai indah, melambangkan keindahan dan kelembutan.",
	"Batik_Kalajengking": "Motif kalajengking memiliki bentuk tegas menyerupai kalajengking, melambangkan keberanian dan kekuatan.",
	"Batik_Merak": "Motif merak terinspirasi dari burung merak dengan bulu indahnya, melambangkan keanggunan dan kemewahan.",
	"Batik_PenariBali": "Motif penari Bali menggambarkan tarian tradisional Bali, melambangkan seni dan budaya yang kaya.",
	"Batik_PesonaBali": "Motif pesona Bali menampilkan keindahan alam dan budaya Bali, melambangkan pesona serta daya tarik pulau dewata.",
	"Batik_Ulamsari": "Motif ulamsari terinspirasi dari tumbuhan dan hewan laut, melambangkan kesuburan dan kelestarian alam.",
	"Batik_Barong": "Motif barong menggambarkan tokoh mitologi Barong Bali, melambangkan kebaikan yang selalu mengalahkan kejahatan."
}

# ===============================
# 4. Konfigurasi Upload Folder
# ===============================
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ===============================
# 5. Route Utama
# ===============================
@app.route("/", methods=["GET", "POST"])
def index():
	prediction = None
	img_path = None
	probs = None
	description = None

	if request.method == "POST":
		file = request.files.get("file")
		if file:
			img_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
			file.save(img_path)

			# Preprocess gambar
			img = image.load_img(img_path, target_size=(224,224))  # sesuai training
			img_array = image.img_to_array(img) / 255.0
			img_array = np.expand_dims(img_array, axis=0)

			# Prediksi
			preds = model.predict(img_array)
			class_idx = np.argmax(preds)
			max_prob = np.max(preds)

			# Threshold check
			if max_prob < 0.75:  # kalau confidence < 75%
				prediction = "Bukan Batik"
				description = "Gambar ini tidak dikenali sebagai motif batik."
				probs = None
			else:
				prediction = class_labels.get(class_idx, "Unknown")
				probs = {class_labels[i]: float(preds[0][i]) for i in range(len(preds[0]))}
				description = batik_descriptions.get(prediction, "Deskripsi tidak tersedia.")

	return render_template(
		"index.html",
		prediction=prediction,
		img_path=img_path,
		probs=probs,
		description=description
	)

# ===============================
# Route Deteksi (akses /deteksi)
# ===============================
@app.route("/deteksi", methods=["GET", "POST"])
def deteksi():
	prediction = None
	img_path = None
	probs = None
	description = None

	if request.method == "POST":
		file = request.files.get("file")
		if file:
			img_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
			file.save(img_path)

			# Preprocess gambar
			img = image.load_img(img_path, target_size=(224,224))
			img_array = image.img_to_array(img) / 255.0
			img_array = np.expand_dims(img_array, axis=0)

			# Prediksi
			preds = model.predict(img_array)
			class_idx = np.argmax(preds)
			max_prob = np.max(preds)

			if max_prob < 0.75:
				prediction = "Bukan Batik"
				description = "Gambar ini tidak dikenali sebagai motif batik."
				probs = None
			else:
				prediction = class_labels.get(class_idx, "Unknown")
				probs = {class_labels[i]: float(preds[0][i]) for i in range(len(preds[0]))}
				description = batik_descriptions.get(prediction, "Deskripsi tidak tersedia.")

	return render_template(
		"deteksi.html",
		prediction=prediction,
		img_path=img_path,
		probs=probs,
		description=description
	)

# ===============================
# 6. Jalankan Flask
# ===============================
if __name__ == "__main__":
	app.run(debug=True)


