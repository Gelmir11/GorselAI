"""
Kendinden Öğrenen Görsel AI
- Klasör/URL'den görsel toplama
- Görselleri anlama ve sınıflandırma
- Öğrendiği görsellerden yeni görsel üretme
- Tkinter GUI
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFilter, ImageEnhance
import os
import threading
import json
import random
import math
import struct
import hashlib
import io
import urllib.request
import re
from pathlib import Path
from collections import defaultdict
import numpy as np

# ===================== NUMPY TABANLI SİNİR AĞI =====================

class NeuralLayer:
    """Basit bir sinir ağı katmanı"""
    def __init__(self, input_size, output_size, activation='relu'):
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.biases = np.zeros((1, output_size))
        self.activation = activation
        self.input_cache = None
        self.z_cache = None

    def forward(self, x):
        self.input_cache = x
        self.z_cache = x @ self.weights + self.biases
        if self.activation == 'relu':
            return np.maximum(0, self.z_cache)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(self.z_cache, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(self.z_cache)
        elif self.activation == 'softmax':
            exp_z = np.exp(self.z_cache - np.max(self.z_cache, axis=1, keepdims=True))
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self.z_cache

    def backward(self, grad_output, learning_rate=0.001):
        if self.activation == 'relu':
            grad_activation = grad_output * (self.z_cache > 0).astype(float)
        elif self.activation == 'sigmoid':
            s = 1 / (1 + np.exp(-np.clip(self.z_cache, -500, 500)))
            grad_activation = grad_output * s * (1 - s)
        elif self.activation == 'tanh':
            t = np.tanh(self.z_cache)
            grad_activation = grad_output * (1 - t**2)
        else:
            grad_activation = grad_output

        grad_weights = self.input_cache.T @ grad_activation
        grad_biases = np.sum(grad_activation, axis=0, keepdims=True)
        grad_input = grad_activation @ self.weights.T

        self.weights -= learning_rate * grad_weights / max(self.input_cache.shape[0], 1)
        self.biases -= learning_rate * grad_biases / max(self.input_cache.shape[0], 1)

        return grad_input


class ImageClassifier:
    """Görsel sınıflandırma modeli - Transfer learning benzeri"""
    def __init__(self):
        self.layers = []
        self.classes = []
        self.trained = False
        self.img_size = 64
        self.feature_size = self.img_size * self.img_size * 3

    def build_network(self, num_classes):
        self.layers = [
            NeuralLayer(self.feature_size, 512, 'relu'),
            NeuralLayer(512, 256, 'relu'),
            NeuralLayer(256, 128, 'relu'),
            NeuralLayer(128, num_classes, 'softmax')
        ]

    def preprocess_image(self, img_path):
        """Görseli numpy array'e çevir"""
        img = Image.open(img_path).convert('RGB').resize((self.img_size, self.img_size))
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr.flatten().reshape(1, -1)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def train(self, image_paths, labels, epochs=50, lr=0.001, callback=None):
        """Modeli eğit"""
        unique_labels = list(set(labels))
        self.classes = unique_labels
        num_classes = len(unique_labels)
        self.build_network(num_classes)

        # Veriyi hazırla
        X = np.vstack([self.preprocess_image(p) for p in image_paths])
        y = np.zeros((len(labels), num_classes))
        for i, label in enumerate(labels):
            y[i, unique_labels.index(label)] = 1

        for epoch in range(epochs):
            # Forward
            output = self.forward(X)

            # Loss (cross-entropy)
            loss = -np.mean(np.sum(y * np.log(output + 1e-8), axis=1))

            # Accuracy
            predictions = np.argmax(output, axis=1)
            true_labels = np.argmax(y, axis=1)
            accuracy = np.mean(predictions == true_labels) * 100

            # Backward
            grad = output - y
            for layer in reversed(self.layers):
                grad = layer.backward(grad, lr)

            if callback and epoch % 5 == 0:
                callback(epoch, epochs, loss, accuracy)

        self.trained = True
        if callback:
            callback(epochs, epochs, loss, accuracy)

    def predict(self, img_path):
        """Görsel sınıflandır"""
        if not self.trained:
            return "Model henüz eğitilmedi!", 0
        x = self.preprocess_image(img_path)
        output = self.forward(x)
        idx = np.argmax(output)
        confidence = output[0, idx] * 100
        return self.classes[idx], confidence

    def save(self, path):
        data = {
            'classes': self.classes,
            'layers': [(l.weights.tolist(), l.biases.tolist(), l.activation) for l in self.layers]
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    def load(self, path):
        with open(path, 'r') as f:
            data = json.load(f)
        self.classes = data['classes']
        self.layers = []
        for w, b, act in data['layers']:
            w_arr = np.array(w)
            layer = NeuralLayer(w_arr.shape[0], w_arr.shape[1], act)
            layer.weights = w_arr
            layer.biases = np.array(b)
            self.layers.append(layer)
        self.trained = True


class ImageGenerator:
    """Basit GAN tabanlı görsel üretici"""
    def __init__(self, img_size=32):
        self.img_size = img_size
        self.latent_dim = 100
        self.img_dim = img_size * img_size * 3
        self.generator_layers = []
        self.discriminator_layers = []
        self.trained = False
        self.build_networks()

    def build_networks(self):
        # Generator: latent -> image
        self.generator_layers = [
            NeuralLayer(self.latent_dim, 256, 'relu'),
            NeuralLayer(256, 512, 'relu'),
            NeuralLayer(512, 1024, 'relu'),
            NeuralLayer(1024, self.img_dim, 'sigmoid')
        ]
        # Discriminator: image -> real/fake
        self.discriminator_layers = [
            NeuralLayer(self.img_dim, 512, 'relu'),
            NeuralLayer(512, 256, 'relu'),
            NeuralLayer(256, 1, 'sigmoid')
        ]

    def generate(self, z=None):
        if z is None:
            z = np.random.randn(1, self.latent_dim)
        x = z
        for layer in self.generator_layers:
            x = layer.forward(x)
        return x

    def discriminate(self, x):
        for layer in self.discriminator_layers:
            x = layer.forward(x)
        return x

    def train(self, image_paths, epochs=100, lr=0.0002, callback=None):
        """GAN eğitimi"""
        # Görselleri yükle
        images = []
        for p in image_paths:
            try:
                img = Image.open(p).convert('RGB').resize((self.img_size, self.img_size))
                arr = np.array(img, dtype=np.float32) / 255.0
                images.append(arr.flatten())
            except:
                continue

        if not images:
            return

        X_real = np.array(images)
        batch_size = min(32, len(images))

        for epoch in range(epochs):
            # Random batch
            idx = np.random.randint(0, len(images), batch_size)
            real_batch = X_real[idx]

            # Gerçek görseller için discriminator eğit
            d_real = self.discriminate(real_batch)
            d_real_loss = -np.mean(np.log(d_real + 1e-8))
            grad_d_real = -(1 / (d_real + 1e-8)) / batch_size
            for layer in reversed(self.discriminator_layers):
                grad_d_real = layer.backward(grad_d_real, lr)

            # Sahte görseller üret
            z = np.random.randn(batch_size, self.latent_dim)
            fake_batch = self.generate(z)

            # Sahte görseller için discriminator eğit
            d_fake = self.discriminate(fake_batch)
            d_fake_loss = -np.mean(np.log(1 - d_fake + 1e-8))
            grad_d_fake = (1 / (1 - d_fake + 1e-8)) / batch_size
            for layer in reversed(self.discriminator_layers):
                grad_d_fake = layer.backward(grad_d_fake, lr)

            # Generator eğit
            z = np.random.randn(batch_size, self.latent_dim)
            fake_batch = self.generate(z)
            d_fake = self.discriminate(fake_batch)
            g_loss = -np.mean(np.log(d_fake + 1e-8))

            grad_g = -(1 / (d_fake + 1e-8)) / batch_size
            for layer in reversed(self.discriminator_layers):
                grad_g = layer.backward(grad_g, 0)  # Don't update discriminator
            for layer in reversed(self.generator_layers):
                grad_g = layer.backward(grad_g, lr)

            d_loss = d_real_loss + d_fake_loss

            if callback and epoch % 10 == 0:
                callback(epoch, epochs, g_loss, d_loss)

        self.trained = True
        if callback:
            callback(epochs, epochs, g_loss, d_loss)

    def generate_image(self):
        """Yeni bir görsel üret ve PIL Image olarak döndür"""
        z = np.random.randn(1, self.latent_dim)
        pixels = self.generate(z)
        pixels = np.clip(pixels.reshape(self.img_size, self.img_size, 3) * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(pixels, 'RGB')

    def save(self, path):
        data = {
            'generator': [(l.weights.tolist(), l.biases.tolist(), l.activation) for l in self.generator_layers],
            'discriminator': [(l.weights.tolist(), l.biases.tolist(), l.activation) for l in self.discriminator_layers]
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    def load(self, path):
        with open(path, 'r') as f:
            data = json.load(f)
        self.generator_layers = []
        for w, b, act in data['generator']:
            w_arr = np.array(w)
            layer = NeuralLayer(w_arr.shape[0], w_arr.shape[1], act)
            layer.weights = w_arr
            layer.biases = np.array(b)
            self.generator_layers.append(layer)
        self.discriminator_layers = []
        for w, b, act in data['discriminator']:
            w_arr = np.array(w)
            layer = NeuralLayer(w_arr.shape[0], w_arr.shape[1], act)
            layer.weights = w_arr
            layer.biases = np.array(b)
            self.discriminator_layers.append(layer)
        self.trained = True


class ImageAnalyzer:
    """Görsel analiz - renk, doku, şekil özellikleri çıkarır"""

    @staticmethod
    def analyze(img_path):
        img = Image.open(img_path).convert('RGB')
        arr = np.array(img)

        analysis = {}

        # Boyut
        analysis['boyut'] = f"{img.width}x{img.height}"

        # Baskın renkler
        pixels = arr.reshape(-1, 3)
        avg_color = pixels.mean(axis=0).astype(int)
        analysis['ortalama_renk'] = f"R:{avg_color[0]} G:{avg_color[1]} B:{avg_color[2]}"

        # Parlaklık
        brightness = np.mean(arr)
        if brightness > 170:
            analysis['parlaklik'] = "Çok Parlak"
        elif brightness > 120:
            analysis['parlaklik'] = "Normal"
        elif brightness > 70:
            analysis['parlaklik'] = "Karanlık"
        else:
            analysis['parlaklik'] = "Çok Karanlık"

        # Renk dağılımı
        r_mean, g_mean, b_mean = avg_color
        if r_mean > g_mean and r_mean > b_mean:
            analysis['baskin_renk'] = "Kırmızı tonları"
        elif g_mean > r_mean and g_mean > b_mean:
            analysis['baskin_renk'] = "Yeşil tonları"
        elif b_mean > r_mean and b_mean > g_mean:
            analysis['baskin_renk'] = "Mavi tonları"
        else:
            analysis['baskin_renk'] = "Dengeli"

        # Kontrast
        contrast = np.std(arr)
        if contrast > 80:
            analysis['kontrast'] = "Yüksek"
        elif contrast > 40:
            analysis['kontrast'] = "Orta"
        else:
            analysis['kontrast'] = "Düşük"

        # Kenar yoğunluğu (basit)
        gray = np.mean(arr, axis=2)
        edges_h = np.abs(np.diff(gray, axis=1)).mean()
        edges_v = np.abs(np.diff(gray, axis=0)).mean()
        edge_density = edges_h + edges_v
        if edge_density > 30:
            analysis['detay'] = "Çok Detaylı"
        elif edge_density > 15:
            analysis['detay'] = "Orta Detaylı"
        else:
            analysis['detay'] = "Az Detaylı / Düz"

        # Dosya boyutu
        file_size = os.path.getsize(img_path)
        if file_size > 1024*1024:
            analysis['dosya_boyutu'] = f"{file_size/(1024*1024):.1f} MB"
        else:
            analysis['dosya_boyutu'] = f"{file_size/1024:.1f} KB"

        return analysis


def scrape_images_from_url(url, save_dir, max_images=20):
    """URL'den görselleri indir"""
    downloaded = []
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        response = urllib.request.urlopen(req, timeout=10)
        html = response.read().decode('utf-8', errors='ignore')

        # img src bul
        img_urls = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html, re.IGNORECASE)

        os.makedirs(save_dir, exist_ok=True)

        for i, img_url in enumerate(img_urls[:max_images]):
            try:
                if img_url.startswith('//'):
                    img_url = 'https:' + img_url
                elif img_url.startswith('/'):
                    from urllib.parse import urlparse
                    parsed = urlparse(url)
                    img_url = f"{parsed.scheme}://{parsed.netloc}{img_url}"
                elif not img_url.startswith('http'):
                    continue

                ext = '.jpg'
                for e in ['.png', '.jpg', '.jpeg', '.gif', '.webp']:
                    if e in img_url.lower():
                        ext = e
                        break

                img_req = urllib.request.Request(img_url, headers=headers)
                img_data = urllib.request.urlopen(img_req, timeout=10).read()

                if len(img_data) > 5000:  # En az 5KB
                    save_path = os.path.join(save_dir, f"web_img_{i}{ext}")
                    with open(save_path, 'wb') as f:
                        f.write(img_data)
                    downloaded.append(save_path)
            except:
                continue
    except Exception as e:
        pass

    return downloaded


# ===================== ANA UYGULAMA =====================

class AIImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 Kendinden Öğrenen Görsel AI")
        self.root.geometry("1100x750")
        self.root.configure(bg='#1a1a2e')

        # Modeller
        self.classifier = ImageClassifier()
        self.generator = ImageGenerator(img_size=32)
        self.analyzer = ImageAnalyzer()

        # Veri
        self.image_paths = []
        self.image_labels = {}
        self.current_image = None

        # Stil
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('Title.TLabel', background='#1a1a2e', foreground='#e94560',
                           font=('Segoe UI', 16, 'bold'))
        self.style.configure('Info.TLabel', background='#1a1a2e', foreground='#eee',
                           font=('Segoe UI', 10))
        self.style.configure('Action.TButton', font=('Segoe UI', 10, 'bold'), padding=8)
        self.style.configure('Tab.TNotebook', background='#16213e')
        self.style.configure('TNotebook.Tab', font=('Segoe UI', 10, 'bold'), padding=[12, 4])

        self.create_ui()

    def create_ui(self):
        # Başlık
        header = tk.Frame(self.root, bg='#16213e', height=60)
        header.pack(fill='x', padx=5, pady=5)
        header.pack_propagate(False)

        title = tk.Label(header, text="🤖 Kendinden Öğrenen Görsel AI",
                        bg='#16213e', fg='#e94560', font=('Segoe UI', 18, 'bold'))
        title.pack(pady=12)

        # Tab sistemi
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)

        # Tab 1: Veri Toplama
        self.tab_data = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(self.tab_data, text='📁 Veri Toplama')
        self.create_data_tab()

        # Tab 2: Eğitim
        self.tab_train = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(self.tab_train, text='🧠 Eğitim')
        self.create_train_tab()

        # Tab 3: Görsel Üretme
        self.tab_generate = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(self.tab_generate, text='🎨 Görsel Üret')
        self.create_generate_tab()

        # Tab 4: Analiz
        self.tab_analyze = tk.Frame(self.notebook, bg='#1a1a2e')
        self.notebook.add(self.tab_analyze, text='🔍 Analiz')
        self.create_analyze_tab()

        # Status bar
        self.status_var = tk.StringVar(value="Hazır")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                            bg='#0f3460', fg='#eee', font=('Segoe UI', 9),
                            anchor='w', padx=10)
        status_bar.pack(fill='x', side='bottom')

    def create_data_tab(self):
        # Sol panel - Kontroller
        left = tk.Frame(self.tab_data, bg='#16213e', width=350)
        left.pack(side='left', fill='y', padx=5, pady=5)
        left.pack_propagate(False)

        tk.Label(left, text="Veri Kaynağı", bg='#16213e', fg='#e94560',
                font=('Segoe UI', 13, 'bold')).pack(pady=10)

        # Klasör seçme
        btn_frame1 = tk.Frame(left, bg='#16213e')
        btn_frame1.pack(fill='x', padx=10, pady=5)
        tk.Button(btn_frame1, text="📁 Klasör Seç", command=self.select_folder,
                 bg='#0f3460', fg='white', font=('Segoe UI', 10, 'bold'),
                 relief='flat', padx=15, pady=8).pack(fill='x')

        # Çoklu dosya
        btn_frame2 = tk.Frame(left, bg='#16213e')
        btn_frame2.pack(fill='x', padx=10, pady=5)
        tk.Button(btn_frame2, text="🖼️ Çoklu Resim Seç", command=self.select_files,
                 bg='#0f3460', fg='white', font=('Segoe UI', 10, 'bold'),
                 relief='flat', padx=15, pady=8).pack(fill='x')

        # URL'den çek
        tk.Label(left, text="URL'den Görsel Çek:", bg='#16213e', fg='#eee',
                font=('Segoe UI', 10)).pack(padx=10, pady=(15,2), anchor='w')
        self.url_entry = tk.Entry(left, font=('Segoe UI', 10), bg='#0f3460', fg='white',
                                 insertbackground='white')
        self.url_entry.pack(fill='x', padx=10, pady=2)
        tk.Button(left, text="🌐 URL'den İndir", command=self.download_from_url,
                 bg='#533483', fg='white', font=('Segoe UI', 10, 'bold'),
                 relief='flat', padx=15, pady=8).pack(fill='x', padx=10, pady=5)

        # Etiketleme
        tk.Label(left, text="─" * 40, bg='#16213e', fg='#333').pack(pady=5)
        tk.Label(left, text="Etiket (Sınıf İsmi):", bg='#16213e', fg='#eee',
                font=('Segoe UI', 10)).pack(padx=10, pady=(5,2), anchor='w')
        self.label_entry = tk.Entry(left, font=('Segoe UI', 10), bg='#0f3460', fg='white',
                                   insertbackground='white')
        self.label_entry.pack(fill='x', padx=10, pady=2)
        self.label_entry.insert(0, "otomatik")

        tk.Button(left, text="🏷️ Seçili Görselleri Etiketle", command=self.label_images,
                 bg='#e94560', fg='white', font=('Segoe UI', 10, 'bold'),
                 relief='flat', padx=15, pady=8).pack(fill='x', padx=10, pady=10)

        # İstatistik
        self.data_stats = tk.Text(left, height=8, bg='#0f3460', fg='#eee',
                                 font=('Consolas', 9), relief='flat')
        self.data_stats.pack(fill='x', padx=10, pady=5)
        self.update_data_stats()

        # Sağ panel - Görsel listesi
        right = tk.Frame(self.tab_data, bg='#1a1a2e')
        right.pack(side='right', fill='both', expand=True, padx=5, pady=5)

        self.image_listbox = tk.Listbox(right, bg='#16213e', fg='#eee',
                                        font=('Consolas', 9), selectmode='extended')
        scrollbar = tk.Scrollbar(right, command=self.image_listbox.yview)
        self.image_listbox.config(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.image_listbox.pack(fill='both', expand=True)
        self.image_listbox.bind('<<ListboxSelect>>', self.on_image_select)

        # Önizleme
        self.preview_label = tk.Label(right, bg='#1a1a2e', text="Önizleme",
                                     fg='#666', font=('Segoe UI', 10))
        self.preview_label.pack(pady=5)

    def create_train_tab(self):
        center = tk.Frame(self.tab_train, bg='#1a1a2e')
        center.pack(fill='both', expand=True, padx=20, pady=20)

        tk.Label(center, text="🧠 Model Eğitimi", bg='#1a1a2e', fg='#e94560',
                font=('Segoe UI', 16, 'bold')).pack(pady=10)

        # Parametreler
        param_frame = tk.Frame(center, bg='#16213e')
        param_frame.pack(fill='x', pady=10, padx=50)

        tk.Label(param_frame, text="Epoch Sayısı:", bg='#16213e', fg='#eee',
                font=('Segoe UI', 10)).grid(row=0, column=0, padx=10, pady=8, sticky='w')
        self.epoch_var = tk.StringVar(value="100")
        tk.Entry(param_frame, textvariable=self.epoch_var, width=10, bg='#0f3460',
                fg='white', font=('Segoe UI', 10)).grid(row=0, column=1, padx=10, pady=8)

        tk.Label(param_frame, text="Öğrenme Hızı:", bg='#16213e', fg='#eee',
                font=('Segoe UI', 10)).grid(row=0, column=2, padx=10, pady=8, sticky='w')
        self.lr_var = tk.StringVar(value="0.001")
        tk.Entry(param_frame, textvariable=self.lr_var, width=10, bg='#0f3460',
                fg='white', font=('Segoe UI', 10)).grid(row=0, column=3, padx=10, pady=8)

        # Butonlar
        btn_frame = tk.Frame(center, bg='#1a1a2e')
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="🧠 Sınıflandırıcı Eğit", command=self.train_classifier,
                 bg='#e94560', fg='white', font=('Segoe UI', 12, 'bold'),
                 relief='flat', padx=20, pady=10).pack(side='left', padx=10)

        tk.Button(btn_frame, text="🎨 Üretici (GAN) Eğit", command=self.train_generator,
                 bg='#533483', fg='white', font=('Segoe UI', 12, 'bold'),
                 relief='flat', padx=20, pady=10).pack(side='left', padx=10)

        # İlerleme
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(center, variable=self.progress_var,
                                        maximum=100, length=500)
        self.progress.pack(pady=10)

        self.train_status = tk.StringVar(value="Eğitim bekleniyor...")
        tk.Label(center, textvariable=self.train_status, bg='#1a1a2e', fg='#eee',
                font=('Segoe UI', 11)).pack(pady=5)

        # Log
        self.train_log = tk.Text(center, height=12, bg='#0f3460', fg='#00ff00',
                                font=('Consolas', 9), relief='flat')
        self.train_log.pack(fill='both', expand=True, padx=50, pady=10)

        # Model kaydet/yükle
        save_frame = tk.Frame(center, bg='#1a1a2e')
        save_frame.pack(pady=5)
        tk.Button(save_frame, text="💾 Modeli Kaydet", command=self.save_model,
                 bg='#0f3460', fg='white', font=('Segoe UI', 9),
                 relief='flat', padx=10, pady=5).pack(side='left', padx=5)
        tk.Button(save_frame, text="📂 Model Yükle", command=self.load_model,
                 bg='#0f3460', fg='white', font=('Segoe UI', 9),
                 relief='flat', padx=10, pady=5).pack(side='left', padx=5)

    def create_generate_tab(self):
        center = tk.Frame(self.tab_generate, bg='#1a1a2e')
        center.pack(fill='both', expand=True, padx=20, pady=20)

        tk.Label(center, text="🎨 Görsel Üretme", bg='#1a1a2e', fg='#e94560',
                font=('Segoe UI', 16, 'bold')).pack(pady=10)

        # Üretim kontrolleri
        ctrl_frame = tk.Frame(center, bg='#16213e')
        ctrl_frame.pack(fill='x', pady=10, padx=50)

        tk.Label(ctrl_frame, text="Üretilecek Adet:", bg='#16213e', fg='#eee',
                font=('Segoe UI', 10)).pack(side='left', padx=10, pady=8)
        self.gen_count_var = tk.StringVar(value="4")
        tk.Entry(ctrl_frame, textvariable=self.gen_count_var, width=5, bg='#0f3460',
                fg='white', font=('Segoe UI', 10)).pack(side='left', padx=5, pady=8)

        tk.Button(ctrl_frame, text="🎨 Üret!", command=self.generate_images,
                 bg='#e94560', fg='white', font=('Segoe UI', 12, 'bold'),
                 relief='flat', padx=20, pady=8).pack(side='left', padx=20)

        tk.Button(ctrl_frame, text="💾 Kaydet", command=self.save_generated,
                 bg='#0f3460', fg='white', font=('Segoe UI', 10),
                 relief='flat', padx=15, pady=8).pack(side='left', padx=5)

        # Üretilen görseller
        self.gen_canvas = tk.Canvas(center, bg='#16213e', height=400)
        self.gen_canvas.pack(fill='both', expand=True, padx=50, pady=10)
        self.generated_images = []

    def create_analyze_tab(self):
        # Sol - kontrol
        left = tk.Frame(self.tab_analyze, bg='#16213e', width=350)
        left.pack(side='left', fill='y', padx=5, pady=5)
        left.pack_propagate(False)

        tk.Label(left, text="🔍 Görsel Analiz", bg='#16213e', fg='#e94560',
                font=('Segoe UI', 13, 'bold')).pack(pady=10)

        tk.Button(left, text="🖼️ Görsel Seç", command=self.analyze_image,
                 bg='#e94560', fg='white', font=('Segoe UI', 11, 'bold'),
                 relief='flat', padx=20, pady=10).pack(fill='x', padx=10, pady=5)

        tk.Button(left, text="🤖 AI ile Sınıflandır", command=self.classify_image,
                 bg='#533483', fg='white', font=('Segoe UI', 11, 'bold'),
                 relief='flat', padx=20, pady=10).pack(fill='x', padx=10, pady=5)

        # Analiz sonuçları
        self.analysis_text = tk.Text(left, height=20, bg='#0f3460', fg='#eee',
                                    font=('Consolas', 10), relief='flat')
        self.analysis_text.pack(fill='both', expand=True, padx=10, pady=10)

        # Sağ - görsel
        right = tk.Frame(self.tab_analyze, bg='#1a1a2e')
        right.pack(side='right', fill='both', expand=True, padx=5, pady=5)

        self.analyze_preview = tk.Label(right, bg='#16213e', text="Görsel seçin",
                                       fg='#666', font=('Segoe UI', 12))
        self.analyze_preview.pack(fill='both', expand=True, padx=10, pady=10)

    # ===================== EYLEMLER =====================

    def select_folder(self):
        folder = filedialog.askdirectory(title="Görsel Klasörü Seçin")
        if folder:
            count = 0
            for f in os.listdir(folder):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp')):
                    full_path = os.path.join(folder, f)
                    if full_path not in self.image_paths:
                        self.image_paths.append(full_path)
                        # Klasör adını otomatik etiket olarak kullan
                        self.image_labels[full_path] = os.path.basename(folder)
                        count += 1
            self.refresh_image_list()
            self.status_var.set(f"✅ {count} görsel eklendi ({folder})")

    def select_files(self):
        files = filedialog.askopenfilenames(
            title="Görselleri Seçin",
            filetypes=[("Görseller", "*.png *.jpg *.jpeg *.gif *.bmp *.webp")]
        )
        count = 0
        for f in files:
            if f not in self.image_paths:
                self.image_paths.append(f)
                self.image_labels[f] = "etiketlenmemiş"
                count += 1
        self.refresh_image_list()
        self.status_var.set(f"✅ {count} görsel eklendi")

    def download_from_url(self):
        url = self.url_entry.get().strip()
        if not url:
            messagebox.showwarning("Uyarı", "Lütfen bir URL girin!")
            return

        self.status_var.set(f"🌐 {url} adresinden görseller indiriliyor...")
        self.root.update()

        save_dir = os.path.join(os.path.expanduser("~"), "ai_images_downloaded")
        downloaded = scrape_images_from_url(url, save_dir)

        for f in downloaded:
            if f not in self.image_paths:
                self.image_paths.append(f)
                self.image_labels[f] = "web"

        self.refresh_image_list()
        self.status_var.set(f"✅ {len(downloaded)} görsel indirildi")

    def label_images(self):
        label = self.label_entry.get().strip()
        if not label:
            messagebox.showwarning("Uyarı", "Lütfen bir etiket girin!")
            return

        selected = self.image_listbox.curselection()
        if not selected:
            messagebox.showwarning("Uyarı", "Lütfen etiketlenecek görselleri seçin!")
            return

        for idx in selected:
            path = self.image_paths[idx]
            self.image_labels[path] = label

        self.refresh_image_list()
        self.status_var.set(f"✅ {len(selected)} görsel '{label}' olarak etiketlendi")

    def refresh_image_list(self):
        self.image_listbox.delete(0, tk.END)
        for path in self.image_paths:
            label = self.image_labels.get(path, "?")
            name = os.path.basename(path)
            self.image_listbox.insert(tk.END, f"[{label}] {name}")
        self.update_data_stats()

    def update_data_stats(self):
        self.data_stats.delete('1.0', tk.END)
        label_counts = defaultdict(int)
        for label in self.image_labels.values():
            label_counts[label] += 1

        self.data_stats.insert(tk.END, f"📊 Toplam Görsel: {len(self.image_paths)}\n")
        self.data_stats.insert(tk.END, f"📁 Sınıf Sayısı: {len(label_counts)}\n")
        self.data_stats.insert(tk.END, "─" * 30 + "\n")
        for label, count in sorted(label_counts.items()):
            self.data_stats.insert(tk.END, f"  [{label}]: {count} görsel\n")

    def on_image_select(self, event):
        selected = self.image_listbox.curselection()
        if selected:
            path = self.image_paths[selected[0]]
            try:
                img = Image.open(path).convert('RGB')
                img.thumbnail((200, 200))
                photo = ImageTk.PhotoImage(img)
                self.preview_label.config(image=photo, text="")
                self.preview_label.image = photo
            except:
                self.preview_label.config(text="Önizleme yüklenemedi", image='')

    def train_classifier(self):
        labeled = [(p, l) for p, l in self.image_labels.items()
                   if l != "etiketlenmemiş" and p in self.image_paths]

        if len(labeled) < 4:
            messagebox.showwarning("Uyarı", "En az 4 etiketli görsel gerekli!")
            return

        labels_set = set(l for _, l in labeled)
        if len(labels_set) < 2:
            messagebox.showwarning("Uyarı", "En az 2 farklı sınıf gerekli!")
            return

        self.train_log.delete('1.0', tk.END)

        def do_train():
            paths = [p for p, _ in labeled]
            labels = [l for _, l in labeled]
            epochs = int(self.epoch_var.get())
            lr = float(self.lr_var.get())

            def callback(epoch, total, loss, acc):
                progress = (epoch / total) * 100
                self.progress_var.set(progress)
                self.train_status.set(f"Epoch {epoch}/{total} - Loss: {loss:.4f} - Accuracy: {acc:.1f}%")
                self.train_log.insert(tk.END, f"Epoch {epoch:4d} | Loss: {loss:.4f} | Acc: {acc:.1f}%\n")
                self.train_log.see(tk.END)
                self.root.update_idletasks()

            self.classifier.train(paths, labels, epochs=epochs, lr=lr, callback=callback)
            self.train_log.insert(tk.END, "\n✅ Sınıflandırıcı eğitimi tamamlandı!\n")
            self.status_var.set("✅ Sınıflandırıcı eğitimi tamamlandı!")

        threading.Thread(target=do_train, daemon=True).start()

    def train_generator(self):
        if len(self.image_paths) < 2:
            messagebox.showwarning("Uyarı", "En az 2 görsel gerekli!")
            return

        self.train_log.delete('1.0', tk.END)

        def do_train():
            epochs = int(self.epoch_var.get())
            lr = float(self.lr_var.get())

            def callback(epoch, total, g_loss, d_loss):
                progress = (epoch / total) * 100
                self.progress_var.set(progress)
                self.train_status.set(f"Epoch {epoch}/{total} - G_Loss: {g_loss:.4f} - D_Loss: {d_loss:.4f}")
                self.train_log.insert(tk.END,
                    f"Epoch {epoch:4d} | G_Loss: {g_loss:.4f} | D_Loss: {d_loss:.4f}\n")
                self.train_log.see(tk.END)
                self.root.update_idletasks()

            self.generator.train(self.image_paths, epochs=epochs, lr=lr, callback=callback)
            self.train_log.insert(tk.END, "\n✅ GAN üretici eğitimi tamamlandı!\n")
            self.status_var.set("✅ GAN üretici eğitimi tamamlandı!")

        threading.Thread(target=do_train, daemon=True).start()

    def generate_images(self):
        if not self.generator.trained:
            messagebox.showwarning("Uyarı", "Önce GAN modelini eğitmelisiniz!")
            return

        count = int(self.gen_count_var.get())
        self.generated_images = []
        self.gen_canvas.delete("all")

        cols = min(count, 4)
        cell_w = 400 // cols
        cell_h = 400 // max(1, (count + cols - 1) // cols)

        for i in range(count):
            img = self.generator.generate_image()
            img_resized = img.resize((cell_w - 10, cell_h - 10), Image.NEAREST)
            self.generated_images.append(img)

            photo = ImageTk.PhotoImage(img_resized)
            col = i % cols
            row = i // cols
            x = col * cell_w + cell_w // 2 + 50
            y = row * cell_h + cell_h // 2 + 10

            self.gen_canvas.create_image(x, y, image=photo)
            if not hasattr(self, '_gen_photos'):
                self._gen_photos = []
            self._gen_photos.append(photo)

        self.status_var.set(f"✅ {count} görsel üretildi!")

    def save_generated(self):
        if not self.generated_images:
            messagebox.showwarning("Uyarı", "Önce görsel üretin!")
            return

        folder = filedialog.askdirectory(title="Kayıt Klasörü Seçin")
        if folder:
            for i, img in enumerate(self.generated_images):
                img_big = img.resize((256, 256), Image.NEAREST)
                img_big.save(os.path.join(folder, f"generated_{i+1}.png"))
            self.status_var.set(f"✅ {len(self.generated_images)} görsel kaydedildi: {folder}")

    def analyze_image(self):
        file = filedialog.askopenfilename(
            title="Analiz Edilecek Görseli Seçin",
            filetypes=[("Görseller", "*.png *.jpg *.jpeg *.gif *.bmp *.webp")]
        )
        if file:
            # Önizleme göster
            try:
                img = Image.open(file).convert('RGB')
                img.thumbnail((450, 450))
                photo = ImageTk.PhotoImage(img)
                self.analyze_preview.config(image=photo, text="")
                self.analyze_preview.image = photo
            except:
                pass

            # Analiz et
            analysis = self.analyzer.analyze(file)
            self.analysis_text.delete('1.0', tk.END)
            self.analysis_text.insert(tk.END, "📊 GÖRSEL ANALİZ RAPORU\n")
            self.analysis_text.insert(tk.END, "═" * 30 + "\n\n")

            for key, value in analysis.items():
                nice_key = key.replace('_', ' ').title()
                self.analysis_text.insert(tk.END, f"▸ {nice_key}: {value}\n")

            self.current_analyze_file = file
            self.status_var.set(f"✅ Analiz tamamlandı: {os.path.basename(file)}")

    def classify_image(self):
        if not self.classifier.trained:
            messagebox.showwarning("Uyarı", "Önce sınıflandırıcıyı eğitmelisiniz!")
            return

        file = getattr(self, 'current_analyze_file', None)
        if not file:
            file = filedialog.askopenfilename(
                title="Sınıflandırılacak Görseli Seçin",
                filetypes=[("Görseller", "*.png *.jpg *.jpeg *.gif *.bmp *.webp")]
            )

        if file:
            label, confidence = self.classifier.predict(file)
            self.analysis_text.insert(tk.END, f"\n\n🤖 AI SINIFLANDIRMA\n")
            self.analysis_text.insert(tk.END, "═" * 30 + "\n")
            self.analysis_text.insert(tk.END, f"▸ Tahmin: {label}\n")
            self.analysis_text.insert(tk.END, f"▸ Güven: %{confidence:.1f}\n")
            self.status_var.set(f"🤖 Tahmin: {label} (%{confidence:.1f})")

    def save_model(self):
        folder = filedialog.askdirectory(title="Model Kayıt Klasörü")
        if folder:
            if self.classifier.trained:
                self.classifier.save(os.path.join(folder, "classifier_model.json"))
            if self.generator.trained:
                self.generator.save(os.path.join(folder, "generator_model.json"))
            self.status_var.set(f"✅ Modeller kaydedildi: {folder}")

    def load_model(self):
        folder = filedialog.askdirectory(title="Model Klasörü Seçin")
        if folder:
            clf_path = os.path.join(folder, "classifier_model.json")
            gen_path = os.path.join(folder, "generator_model.json")
            loaded = []
            if os.path.exists(clf_path):
                self.classifier.load(clf_path)
                loaded.append("Sınıflandırıcı")
            if os.path.exists(gen_path):
                self.generator.load(gen_path)
                loaded.append("Üretici")
            if loaded:
                self.status_var.set(f"✅ Yüklendi: {', '.join(loaded)}")
            else:
                messagebox.showwarning("Uyarı", "Model dosyası bulunamadı!")


def main():
    root = tk.Tk()
    app = AIImageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
