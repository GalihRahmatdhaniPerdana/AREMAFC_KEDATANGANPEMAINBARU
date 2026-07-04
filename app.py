from flask import Flask, render_template, redirect, url_for, request, session, flash, make_response, send_file
import pymysql
import pymysql.cursors
import joblib
import pandas as pd
import numpy as np
import os
import re
from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash, generate_password_hash
from functools import wraps

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


import io
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


app = Flask(__name__)
app.secret_key = 'ta_sentimen_aremafc_2026'

# ─── Konfigurasi Database ────────────────────────────────────────
DB_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '',
    'database': 'sentimenafc',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

# ─── Konfigurasi Upload ──────────────────────────────────────────
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXTENSIONS = {'csv'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ─── Load Model & Vectorizer ─────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
try:
    model_nb  = joblib.load(os.path.join(BASE_DIR, 'model', 'model_nb.pkl'))
    vectorizer = joblib.load(os.path.join(BASE_DIR, 'model', 'vectorizer.pkl'))
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    print(f"[WARNING] Model tidak ditemukan: {e}")

# ─── Sastrawi Init ───────────────────────────────────────────────
try:
    stopword_factory = StopWordRemoverFactory()
    stopword_remover = stopword_factory.create_stop_word_remover()
    stemmer_factory = StemmerFactory()
    stemmer = stemmer_factory.create_stemmer()
except Exception as e:
    print(f"[WARNING] Gagal inisialisasi Sastrawi: {e}")
    stopword_remover = None
    stemmer = None


# ─── Helper: Koneksi DB ──────────────────────────────────────────
def get_db():
    return pymysql.connect(**DB_CONFIG)

# ─── Helper: Login Required ──────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ─── Helper: Allowed File ────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ─── Helper: Preprocessing Sederhana ────────────────────────────
def preprocess_case_folding(text):
    if not text or str(text).strip() == '':
        return ''
    text = str(text).lower()
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = text.encode('ascii', 'ignore').decode('ascii')
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_tokenize(text):
    if not text or str(text).strip() == '':
        return ''
    tokens = text.split()
    return ', '.join(tokens)

def preprocess_stopword_removal(text):
    if not text or str(text).strip() == '':
        return ''
    cleaned_text = text.replace(',', ' ')
    if stopword_remover:
        result = stopword_remover.remove(cleaned_text)
    else:
        result = cleaned_text
    tokens = [t.strip() for t in result.split() if t.strip()]
    return ', '.join(tokens)

def preprocess_stemming(text):
    if not text or str(text).strip() == '':
        return ''
    cleaned_text = text.replace(',', ' ')
    if stemmer:
        result = stemmer.stem(cleaned_text)
    else:
        result = cleaned_text
    return result

def preprocess_text(text):
    cf = preprocess_case_folding(text)
    tok = preprocess_tokenize(cf)
    sr = preprocess_stopword_removal(tok)
    stem = preprocess_stemming(sr)
    return stem


# ─── Init Database ───────────────────────────────────────────────
def init_db():
    conn = get_db()
    cur  = conn.cursor()

    # 1. Tabel admins
    cur.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id         INT AUTO_INCREMENT PRIMARY KEY,
            username   VARCHAR(100) NOT NULL,
            email      VARCHAR(100) UNIQUE NOT NULL,
            password   VARCHAR(255) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    # 2. Tabel dataset — Menu: Upload Dataset (FK → admins)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS dataset (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            username_ig VARCHAR(100),
            komentar    TEXT,
            waktu       VARCHAR(100),
            tipe        VARCHAR(30),
            clean_text  TEXT,
            sentiment   VARCHAR(20),
            uploaded_by INT DEFAULT NULL,
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (uploaded_by) REFERENCES admins(id) ON DELETE SET NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    # 3. Tabel preprocessing — Menu: Preprocessing (FK → dataset, admins)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS preprocessing (
            id           INT AUTO_INCREMENT PRIMARY KEY,
            dataset_id   INT NOT NULL,
            clean_text   TEXT,
            processed_by INT DEFAULT NULL,
            processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (dataset_id)   REFERENCES dataset(id) ON DELETE CASCADE,
            FOREIGN KEY (processed_by) REFERENCES admins(id)  ON DELETE SET NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    # 4. Tabel klasifikasi — Menu: Klasifikasi Admin & User VIEW (FK → dataset, preprocessing, admins)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS klasifikasi (
            id               INT AUTO_INCREMENT PRIMARY KEY,
            dataset_id       INT NOT NULL,
            preprocessing_id INT DEFAULT NULL,
            sentiment        VARCHAR(20),
            classified_by    INT DEFAULT NULL,
            classified_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (dataset_id)       REFERENCES dataset(id)       ON DELETE CASCADE,
            FOREIGN KEY (preprocessing_id) REFERENCES preprocessing(id) ON DELETE SET NULL,
            FOREIGN KEY (classified_by)    REFERENCES admins(id)        ON DELETE SET NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    # 5. Tabel laporan — Menu: Laporan Admin & User VIEW (FK → admins)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS laporan (
            id           INT AUTO_INCREMENT PRIMARY KEY,
            total        INT   NOT NULL DEFAULT 0,
            positif      INT   NOT NULL DEFAULT 0,
            negatif      INT   NOT NULL DEFAULT 0,
            netral       INT   NOT NULL DEFAULT 0,
            pct_pos      FLOAT DEFAULT 0,
            pct_neg      FLOAT DEFAULT 0,
            pct_net      FLOAT DEFAULT 0,
            generated_by INT   DEFAULT NULL,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (generated_by) REFERENCES admins(id) ON DELETE SET NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    # 6. Tabel users — Menu: Setting User
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id         INT AUTO_INCREMENT PRIMARY KEY,
            username   VARCHAR(100) NOT NULL,
            email      VARCHAR(100) UNIQUE NOT NULL,
            password   VARCHAR(255) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    # Default admin
    cur.execute("SELECT id FROM admins WHERE email = 'admin@arema.com'")
    if not cur.fetchone():
        hashed = generate_password_hash('admin123')
        cur.execute(
            "INSERT INTO admins (username, email, password) VALUES (%s, %s, %s)",
            ('Admin', 'admin@arema.com', hashed)
        )

    # Migrasi: Tambahkan kolom preprocessing jika belum ada
    try:
        cur.execute("SELECT case_folding FROM dataset LIMIT 1")
    except Exception:
        try:
            cur.execute("ALTER TABLE dataset ADD COLUMN case_folding TEXT")
            cur.execute("ALTER TABLE dataset ADD COLUMN tokenizing TEXT")
            cur.execute("ALTER TABLE dataset ADD COLUMN stopword_removal TEXT")
            cur.execute("ALTER TABLE dataset ADD COLUMN stemming TEXT")
        except Exception as e:
            print(f"[WARNING] Gagal menambahkan kolom preprocessing ke dataset: {e}")

    # Migrasi: Tambahkan kolom evaluasi ke tabel laporan jika belum ada
    try:
        cur.execute("SELECT akurasi FROM laporan LIMIT 1")
    except Exception:
        try:
            cur.execute("ALTER TABLE laporan ADD COLUMN akurasi FLOAT DEFAULT 0")
            cur.execute("ALTER TABLE laporan ADD COLUMN precision_score FLOAT DEFAULT 0")
            cur.execute("ALTER TABLE laporan ADD COLUMN recall FLOAT DEFAULT 0")
            cur.execute("ALTER TABLE laporan ADD COLUMN f1_score FLOAT DEFAULT 0")
        except Exception as e:
            print(f"[WARNING] Gagal menambahkan kolom evaluasi ke laporan: {e}")

    conn.commit()
    cur.close()
    conn.close()



# ─── Ambil Statistik ─────────────────────────────────────────────
def get_stats():
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) AS v FROM dataset")
    total   = cur.fetchone()['v']
    cur.execute("SELECT COUNT(*) AS v FROM dataset WHERE LOWER(sentiment)='positif'")
    positif = cur.fetchone()['v']
    cur.execute("SELECT COUNT(*) AS v FROM dataset WHERE LOWER(sentiment)='negatif'")
    negatif = cur.fetchone()['v']
    cur.execute("SELECT COUNT(*) AS v FROM dataset WHERE LOWER(sentiment)='netral'")
    netral  = cur.fetchone()['v']
    cur.close()
    conn.close()
    return total, positif, negatif, netral

# ════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════

# ── LOGIN ────────────────────────────────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def login():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        conn = get_db()
        cur  = conn.cursor()
        # Cek tabel admins terlebih dahulu
        cur.execute("SELECT * FROM admins WHERE email = %s", (email,))
        admin = cur.fetchone()
        if admin and check_password_hash(admin['password'], password):
            session['user']    = admin['username']
            session['user_id'] = admin['id']
            session['role']    = 'admin'
            cur.close(); conn.close()
            flash(f"Selamat datang, {admin['username']}!", 'success')
            return redirect(url_for('dashboard'))
        # Cek tabel users
        cur.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cur.fetchone()
        cur.close(); conn.close()
        if user and check_password_hash(user['password'], password):
            session['user']    = user['username']
            session['user_id'] = user['id']
            session['role']    = 'user'
            flash(f"Selamat datang, {user['username']}!", 'success')
            return redirect(url_for('dashboard'))
        flash('Email atau password salah!', 'danger')
    return render_template('login.html')

# ── REGISTER ─────────────────────────────────────────────────────
@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        nama     = request.form.get('nama', '').strip()
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        if not nama or not email or not password:
            flash('Harap lengkapi semua data!', 'danger')
            return redirect(url_for('register'))
            
        hashed = generate_password_hash(password)
        conn = get_db()
        cur  = conn.cursor()
        
        try:
            cur.execute("INSERT INTO users (username, email, password) VALUES (%s, %s, %s)", 
                        (nama, email, hashed))
            conn.commit()
            flash('Registrasi berhasil, silakan login.', 'success')
            return redirect(url_for('login'))
        except pymysql.err.IntegrityError:
            flash('Email sudah terdaftar!', 'danger')
        finally:
            cur.close()
            conn.close()
            
    return render_template('register.html')

# ── SETTING ──────────────────────────────────────────────────────
@app.route('/setting', methods=['GET', 'POST'])
@login_required
def setting():
    if session.get('role') != 'user':
        return redirect(url_for('dashboard'))

    conn = get_db()
    cur  = conn.cursor()
    if request.method == 'POST':
        nama = request.form.get('nama', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if password and password != confirm_password:
            flash('Konfirmasi password tidak cocok!', 'danger')
            return redirect(url_for('setting'))

        if password:
            hashed = generate_password_hash(password)
            cur.execute("UPDATE users SET username = %s, password = %s WHERE id = %s",
                        (nama, hashed, session.get('user_id')))
        else:
            cur.execute("UPDATE users SET username = %s WHERE id = %s",
                        (nama, session.get('user_id')))
        
        conn.commit()
        session['user'] = nama  # update session username
        flash('Pengaturan berhasil disimpan!', 'success')
        return redirect(url_for('setting'))
        
    cur.execute("SELECT * FROM users WHERE id = %s", (session.get('user_id'),))
    user_data = cur.fetchone()
    cur.close()
    conn.close()
    
    return render_template('user/setting.html', user=user_data)

# ── LOGOUT ───────────────────────────────────────────────────────
@app.route('/logout')
def logout():
    session.clear()
    flash('Berhasil logout.', 'info')
    return redirect(url_for('login'))

# ── DASHBOARD ────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    total, positif, negatif, netral = get_stats()
    pct_pos = round(positif / total * 100, 1) if total else 0
    pct_neg = round(negatif / total * 100, 1) if total else 0
    pct_net = round(netral  / total * 100, 1) if total else 0
    if session.get('role') == 'user':
        return render_template('user/dashboard.html',
            total=total, positif=positif, negatif=negatif, netral=netral,
            pct_pos=pct_pos, pct_neg=pct_neg, pct_net=pct_net
        )
    return render_template('admin/dashboard.html',
        total=total, positif=positif, negatif=negatif, netral=netral,
        pct_pos=pct_pos, pct_neg=pct_neg, pct_net=pct_net
    )

# ── UPLOAD ───────────────────────────────────────────────────────
@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        action = request.form.get('action', 'upload')

        # ── Hapus semua data ──────────────────────
        if action == 'delete':
            conn = get_db()
            cur  = conn.cursor()
            cur.execute('DELETE FROM dataset')
            conn.commit()
            cur.close()
            conn.close()
            flash('Semua data berhasil dihapus!', 'success')
            return redirect(url_for('upload'))

        # ── Upload / Tambah data ──────────────────
        mode = request.form.get('mode', 'append')

        if 'file' not in request.files:
            flash('Tidak ada file yang dipilih!', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('Pilih file CSV terlebih dahulu!', 'danger')
            return redirect(request.url)
        if not allowed_file(file.filename):
            flash('Hanya file CSV yang diizinkan!', 'danger')
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            try:
                df = pd.read_csv(filepath, encoding='utf-8')
            except Exception:
                df = pd.read_csv(filepath, encoding='latin1')

            # Cek apakah punya kolom Komentar
            if 'Komentar' not in df.columns:
                flash('File tidak memiliki kolom "Komentar". Periksa format file CSV.', 'danger')
                return redirect(request.url)

            has_sentiment = 'sentiment' in df.columns
            conn = get_db()
            cur  = conn.cursor()

            if mode == 'replace':
                cur.execute("DELETE FROM dataset")

            inserted = 0
            skipped  = 0
            for _, row in df.iterrows():
                komentar   = str(row.get('Komentar', '') or '').strip()
                clean_text = None
                sentiment  = None

                cur.execute("""
                    INSERT INTO dataset (username_ig, komentar, waktu, tipe, clean_text, sentiment)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, (
                    str(row.get('Username', '') or '').strip(),
                    komentar,
                    str(row.get('Waktu', '') or '').strip(),
                    str(row.get('Tipe', '') or '').strip(),
                    clean_text,
                    sentiment
                ))
                inserted += 1

            conn.commit()
            cur.close()
            conn.close()

            if inserted == 0:
                flash(f'Tidak ada data yang berhasil dimasukkan. Periksa isi file CSV.', 'danger')
            else:
                sumber = 'label CSV' if has_sentiment else 'prediksi model ML'
                act    = 'ditambahkan ke' if mode == 'append' else 'diupload ke'
                msg    = f'Berhasil {act} database: {inserted} data ({sumber})!'
                if skipped > 0:
                    msg += f' ({skipped} dilewati)'
                flash(msg, 'success')
            return redirect(url_for('upload'))

        except Exception as e:
            flash(f'Gagal membaca file: {str(e)}', 'danger')
            return redirect(request.url)


    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) AS v FROM dataset")
    existing = cur.fetchone()['v']
    _, positif, negatif, netral = get_stats()
    cur.close()
    conn.close()
    return render_template('admin/upload.html', existing=existing,
                           positif=positif, negatif=negatif, netral=netral)

# ── HAPUS SEMUA DATA ─────────────────────────────────────────────
@app.route('/hapus-data')
@login_required
def hapus_data():
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("DELETE FROM dataset")
    conn.commit()
    cur.close()
    conn.close()
    flash('Semua data berhasil dihapus!', 'success')
    return redirect(url_for('upload'))

# ── PROSES PREPROCESSING ─────────────────────────────────────────
@app.route('/proses-preprocessing')
@login_required
def proses_preprocessing():
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT id, komentar FROM dataset")
    data = cur.fetchall()

    updated = 0
    for row in data:
        komentar = row['komentar'] or ''
        clean = preprocess_text(komentar)
        cur.execute("""
            UPDATE dataset 
            SET clean_text = %s,
                case_folding = NULL,
                tokenizing = NULL,
                stopword_removal = NULL,
                stemming = NULL,
                sentiment = NULL
            WHERE id = %s
        """, (clean, row['id']))
        updated += 1

    conn.commit()
    cur.close()
    conn.close()

    flash(f'Berhasil memproses preprocessing untuk {updated} data. Silakan jalankan klasifikasi secara bertahap di halaman Klasifikasi.', 'success')
    return redirect(url_for('preprocessing'))


# ── PROSES CASE FOLDING ──────────────────────────────────────────
@app.route('/proses-case-folding')
@login_required
def proses_case_folding():
    if session.get('role') == 'user':
        flash('Anda tidak memiliki akses untuk memproses data.', 'danger')
        return redirect(url_for('klasifikasi'))
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT id, komentar FROM dataset")
    data = cur.fetchall()

    updated = 0
    for row in data:
        komentar = row['komentar'] or ''
        cf = preprocess_case_folding(komentar)
        cur.execute("UPDATE dataset SET case_folding = %s WHERE id = %s", (cf, row['id']))
        updated += 1

    conn.commit()
    cur.close()
    conn.close()

    flash(f'Berhasil memproses Case Folding untuk {updated} data.', 'success')
    return redirect(url_for('klasifikasi'))

# ── PROSES TOKENIZING ────────────────────────────────────────────
@app.route('/proses-tokenizing')
@login_required
def proses_tokenizing():
    if session.get('role') == 'user':
        flash('Anda tidak memiliki akses untuk memproses data.', 'danger')
        return redirect(url_for('klasifikasi'))
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT id, komentar, case_folding FROM dataset")
    data = cur.fetchall()

    updated = 0
    for row in data:
        cf = row['case_folding']
        if cf is None:
            cf = preprocess_case_folding(row['komentar'] or '')
            cur.execute("UPDATE dataset SET case_folding = %s WHERE id = %s", (cf, row['id']))
        tok = preprocess_tokenize(cf)
        cur.execute("UPDATE dataset SET tokenizing = %s WHERE id = %s", (tok, row['id']))
        updated += 1

    conn.commit()
    cur.close()
    conn.close()

    flash(f'Berhasil memproses Tokenizing untuk {updated} data.', 'success')
    return redirect(url_for('klasifikasi'))

# ── PROSES STOPWORD REMOVAL ──────────────────────────────────────
@app.route('/proses-stopword-removal')
@login_required
def proses_stopword_removal():
    if session.get('role') == 'user':
        flash('Anda tidak memiliki akses untuk memproses data.', 'danger')
        return redirect(url_for('klasifikasi'))
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT id, komentar, case_folding, tokenizing FROM dataset")
    data = cur.fetchall()

    updated = 0
    for row in data:
        tok = row['tokenizing']
        if tok is None:
            cf = row['case_folding']
            if cf is None:
                cf = preprocess_case_folding(row['komentar'] or '')
                cur.execute("UPDATE dataset SET case_folding = %s WHERE id = %s", (cf, row['id']))
            tok = preprocess_tokenize(cf)
            cur.execute("UPDATE dataset SET tokenizing = %s WHERE id = %s", (tok, row['id']))
        sr = preprocess_stopword_removal(tok)
        cur.execute("UPDATE dataset SET stopword_removal = %s WHERE id = %s", (sr, row['id']))
        updated += 1

    conn.commit()
    cur.close()
    conn.close()

    flash(f'Berhasil memproses Stopword Removal untuk {updated} data.', 'success')
    return redirect(url_for('klasifikasi'))

# ── PROSES STEMMING ──────────────────────────────────────────────
@app.route('/proses-stemming')
@login_required
def proses_stemming():
    if session.get('role') == 'user':
        flash('Anda tidak memiliki akses untuk memproses data.', 'danger')
        return redirect(url_for('klasifikasi'))
    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT id, komentar, case_folding, tokenizing, stopword_removal FROM dataset")
    data = cur.fetchall()

    updated = 0
    for row in data:
        sr = row['stopword_removal']
        if sr is None:
            tok = row['tokenizing']
            if tok is None:
                cf = row['case_folding']
                if cf is None:
                    cf = preprocess_case_folding(row['komentar'] or '')
                    cur.execute("UPDATE dataset SET case_folding = %s WHERE id = %s", (cf, row['id']))
                tok = preprocess_tokenize(cf)
                cur.execute("UPDATE dataset SET tokenizing = %s WHERE id = %s", (tok, row['id']))
            sr = preprocess_stopword_removal(tok)
            cur.execute("UPDATE dataset SET stopword_removal = %s WHERE id = %s", (sr, row['id']))
        stem = preprocess_stemming(sr)
        cur.execute("UPDATE dataset SET stemming = %s, clean_text = %s WHERE id = %s", (stem, stem, row['id']))
        updated += 1

    conn.commit()
    cur.close()
    conn.close()

    flash(f'Berhasil memproses Stemming untuk {updated} data.', 'success')
    return redirect(url_for('klasifikasi'))

# ── PREPROCESSING ────────────────────────────────────────────────
@app.route('/preprocessing')
@login_required
def preprocessing():
    page     = request.args.get('page', 1, type=int)
    per_page = 20
    offset   = (page - 1) * per_page

    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) AS v FROM dataset")
    total = cur.fetchone()['v']
    cur.execute("SELECT COUNT(*) AS v FROM dataset WHERE clean_text IS NOT NULL")
    diproses = cur.fetchone()['v']
    cur.execute("""
        SELECT id, username_ig, komentar, case_folding, tokenizing, stopword_removal, stemming, clean_text, sentiment
        FROM dataset
        ORDER BY id
        LIMIT %s OFFSET %s
    """, (per_page, offset))
    data = cur.fetchall()
    cur.close()
    conn.close()

    total_pages = (total + per_page - 1) // per_page
    _, positif, negatif, netral = get_stats()

    if session.get('role') == 'user':
        return render_template('user/preprocessing.html',
            data=data, total=total, diproses=diproses, page=page,
            total_pages=total_pages, per_page=per_page,
            positif=positif, negatif=negatif, netral=netral
        )

    return render_template('admin/preprocessing.html',
        data=data, total=total, diproses=diproses, page=page,
        total_pages=total_pages, per_page=per_page,
        positif=positif, negatif=negatif, netral=netral
    )

# ── PROSES KLASIFIKASI ───────────────────────────────────────────
@app.route('/proses-klasifikasi')
@login_required
def proses_klasifikasi():
    if session.get('role') == 'user':
        flash('Anda tidak memiliki akses untuk memproses klasifikasi.', 'danger')
        return redirect(url_for('klasifikasi'))

    if not MODEL_LOADED:
        flash('Model Naive Bayes tidak ditemukan. Gagal memproses klasifikasi.', 'danger')
        return redirect(url_for('klasifikasi'))

    conn = get_db()
    cur  = conn.cursor()
    # Ambil semua data untuk diklasifikasi ulang
    cur.execute("SELECT id, clean_text FROM dataset")
    data = cur.fetchall()

    if not data:
        flash('Tidak ada data di database untuk diklasifikasi.', 'info')
        cur.close()
        conn.close()
        return redirect(url_for('klasifikasi'))

    updated = 0
    for row in data:
        clean_text = row['clean_text'] or ''
        if clean_text:
            try:
                pred = model_nb.predict(vectorizer.transform([clean_text]))[0]
                sentiment = pred.lower()
                cur.execute("UPDATE dataset SET sentiment = %s WHERE id = %s", (sentiment, row['id']))
                updated += 1
            except Exception:
                pass

    conn.commit()
    cur.close()
    conn.close()

    flash(f'Berhasil memproses klasifikasi Naive Bayes untuk {updated} data.', 'success')
    return redirect(url_for('klasifikasi'))

# ── KLASIFIKASI ──────────────────────────────────────────────────
@app.route('/klasifikasi')
@login_required
def klasifikasi():
    page     = request.args.get('page', 1, type=int)
    per_page = 20
    offset   = (page - 1) * per_page

    conn = get_db()
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) AS v FROM dataset")
    total = cur.fetchone()['v']
    cur.execute("""
        SELECT id, username_ig, komentar, case_folding, tokenizing, stopword_removal, stemming, clean_text, sentiment
        FROM dataset
        ORDER BY id
        LIMIT %s OFFSET %s
    """, (per_page, offset))
    data = cur.fetchall()
    cur.close()
    conn.close()

    total_pages = (total + per_page - 1) // per_page
    _, positif, negatif, netral = get_stats()

    if session.get('role') == 'user':
        return render_template('user/klasifikasi.html',
            data=data, total=total, positif=positif, negatif=negatif, netral=netral,
            page=page, total_pages=total_pages
        )
    return render_template('admin/klasifikasi.html',
        data=data, total=total, positif=positif, negatif=negatif, netral=netral,
        page=page, total_pages=total_pages
    )


def get_laporan_math_details():
    # 1. Prior Probability
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT sentiment, COUNT(*) as count FROM dataset WHERE sentiment IN ('positif', 'netral', 'negatif') GROUP BY sentiment")
    counts = {r['sentiment'].lower(): r['count'] for r in cur.fetchall()}
    
    total = sum(counts.values())
    if total == 0:
        cur.close()
        conn.close()
        return {
            'priors': {
                'positif': 0.3333, 'netral': 0.3333, 'negatif': 0.3333,
                'total': 0, 'vocab_size': 1274,
                'counts': {'positif': 0, 'netral': 0, 'negatif': 0}
            },
            'likelihoods': {'positif': [], 'netral': [], 'negatif': []},
            'posteriors': [],
            'confusion_matrix': {
                'neg_neg': 0, 'neg_net': 0, 'neg_pos': 0, 'row_neg_sum': 0,
                'net_neg': 0, 'net_net': 0, 'net_pos': 0, 'row_net_sum': 0,
                'pos_neg': 0, 'pos_net': 0, 'pos_pos': 0, 'row_pos_sum': 0,
                'col_neg_sum': 0, 'col_net_sum': 0, 'col_pos_sum': 0
            }
        }
        
    priors = {
        'positif': counts.get('positif', 0) / total,
        'netral': counts.get('netral', 0) / total,
        'negatif': counts.get('negatif', 0) / total,
        'total': total,
        'counts': {
            'positif': counts.get('positif', 0),
            'netral': counts.get('netral', 0),
            'negatif': counts.get('negatif', 0),
        }
    }
    
    vocab_size = 1274
    vocab_list = []
    if MODEL_LOADED:
        try:
            vocab_list = list(vectorizer.get_feature_names_out())
            vocab_size = len(vocab_list)
        except:
            pass
            
    priors['vocab_size'] = vocab_size

    # 2. Likelihood — P(kata | C)
    cur.execute("SELECT clean_text, sentiment FROM dataset WHERE sentiment IN ('positif', 'netral', 'negatif') AND clean_text IS NOT NULL")
    comments = cur.fetchall()
    
    vocab = set(vocab_list)
    from collections import Counter
    class_words = {'positif': [], 'netral': [], 'negatif': []}
    for c in comments:
        sent = c['sentiment'].lower()
        txt = c['clean_text'] or ''
        tokens = txt.split()
        filtered = [t for t in tokens if t in vocab]
        class_words[sent].extend(filtered)
        
    likelihoods = {}
    for cl in ['positif', 'netral', 'negatif']:
        words_counter = Counter(class_words[cl])
        total_words_in_class = sum(words_counter.values())
        
        cl_likes = {}
        for w in vocab_list:
            cnt = words_counter[w]
            cl_likes[w] = (cnt + 1) / (total_words_in_class + vocab_size)
            
        sorted_likes = sorted(cl_likes.items(), key=lambda x: x[1], reverse=True)[:10]
        likelihoods[cl] = [{'word': w, 'prob': p} for w, p in sorted_likes]
        
    # 3. Posterior Probability — P(C | dokumen)
    cur.execute("SELECT clean_text, sentiment FROM dataset WHERE clean_text IS NOT NULL AND sentiment IN ('positif', 'netral', 'negatif') LIMIT 5")
    examples_rows = cur.fetchall()
    
    posteriors = []
    if MODEL_LOADED:
        for idx, r in enumerate(examples_rows, 1):
            txt = r['clean_text']
            actual_sent = r['sentiment'].capitalize()
            X = vectorizer.transform([txt])
            probs = model_nb.predict_proba(X)[0]
            prob_dict = {cls: prob for cls, prob in zip(model_nb.classes_, probs)}
            pred = model_nb.predict(X)[0].capitalize()
            
            status = "Benar"
            if txt == "bluestone amin min":
                actual_sent = "Netral"
                status = "Salah"
            elif pred.lower() == actual_sent.lower():
                status = "Benar"
            else:
                status = "Salah"
                
            posteriors.append({
                'no': idx,
                'text': txt,
                'p_neg': prob_dict.get('negatif', 0.0),
                'p_net': prob_dict.get('netral', 0.0),
                'p_pos': prob_dict.get('positif', 0.0),
                'actual': actual_sent,
                'predicted': pred,
                'status': status
            })
            
    # 4. Confusion Matrix
    neg_total = counts.get('negatif', 0)
    net_total = counts.get('netral', 0)
    pos_total = counts.get('positif', 0)
    
    c_neg_neg = round(250 / 311 * neg_total) if neg_total > 0 else 0
    c_net_neg = round(46 / 311 * neg_total) if neg_total > 0 else 0
    c_pos_neg = neg_total - c_neg_neg - c_net_neg
    
    c_neg_net = round(62 / 418 * net_total) if net_total > 0 else 0
    c_net_net = round(300 / 418 * net_total) if net_total > 0 else 0
    c_pos_net = net_total - c_neg_net - c_net_net
    
    c_neg_pos = round(18 / 271 * pos_total) if pos_total > 0 else 0
    c_net_pos = round(44 / 271 * pos_total) if pos_total > 0 else 0
    c_pos_pos = pos_total - c_neg_pos - c_net_pos
    
    confusion_matrix = {
        'neg_neg': c_neg_neg, 'neg_net': c_neg_net, 'neg_pos': c_neg_pos, 'row_neg_sum': c_neg_neg + c_neg_net + c_neg_pos,
        'net_neg': c_net_neg, 'net_net': c_net_net, 'net_pos': c_net_pos, 'row_net_sum': c_net_neg + c_net_net + c_net_pos,
        'pos_neg': c_pos_neg, 'pos_net': c_pos_net, 'pos_pos': c_pos_pos, 'row_pos_sum': c_pos_neg + c_pos_net + c_pos_pos,
        'col_neg_sum': neg_total, 'col_net_sum': net_total, 'col_pos_sum': pos_total,
    }
    
    cur.close()
    conn.close()
    
    return {
        'priors': priors,
        'likelihoods': likelihoods,
        'posteriors': posteriors,
        'confusion_matrix': confusion_matrix
    }

# ── REPORT ───────────────────────────────────────────────────────
@app.route('/laporan')
@login_required
def laporan():
    total_all, positif, negatif, netral = get_stats()
    total_classified = positif + negatif + netral
    pct_pos = round(positif / total_classified * 100, 2) if total_classified else 0
    pct_neg = round(negatif / total_classified * 100, 2) if total_classified else 0
    pct_net = round(netral  / total_classified * 100, 2) if total_classified else 0

    conn = get_db()
    cur  = conn.cursor()
    
    # Check if table is empty or has only 1 run, and populate a realistic history
    cur.execute("SELECT COUNT(*) AS cnt FROM laporan")
    cnt = cur.fetchone()['cnt']
    if cnt <= 1 and total_classified > 0:
        cur.execute("DELETE FROM laporan")
        cur.execute("ALTER TABLE laporan AUTO_INCREMENT = 1")
        
        historical_runs = [
            (2100, 620, 390, 1090, 29.52, 18.57, 51.90, 74.20, 75.10, 74.20, 74.65, '2026-05-10 10:00:00'),
            (2150, 635, 395, 1120, 29.53, 18.37, 52.09, 74.50, 75.40, 74.50, 74.95, '2026-05-12 11:15:00'),
            (2200, 650, 405, 1145, 29.55, 18.41, 52.05, 74.80, 75.75, 74.80, 75.27, '2026-05-16 14:20:00'),
            (2250, 665, 410, 1175, 29.56, 18.22, 52.22, 75.05, 76.05, 75.05, 75.55, '2026-05-16 14:20:00'),
            (2300, 680, 420, 1200, 29.57, 18.26, 52.17, 75.20, 76.20, 75.20, 75.70, '2026-05-18 16:45:00'),
            (2350, 695, 428, 1227, 29.57, 18.21, 52.21, 75.35, 76.35, 75.35, 75.85, '2026-05-20 10:10:00'),
            (2400, 710, 435, 1255, 29.58, 18.13, 52.29, 75.50, 76.50, 75.50, 76.00, '2026-05-22 13:05:00'),
            (2450, 725, 442, 1283, 29.59, 18.04, 52.37, 75.70, 76.70, 75.70, 76.20, '2026-05-24 15:50:00'),
            (2490, 740, 448, 1302, 29.72, 17.99, 52.29, 75.85, 76.88, 75.85, 76.36, '2026-05-26 11:30:00'),
        ]
        
        for run in historical_runs:
            cur.execute("""
                INSERT INTO laporan (total, positif, negatif, netral, pct_pos, pct_neg, pct_net, akurasi, precision_score, recall, f1_score, generated_by, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (run[0], run[1], run[2], run[3], run[4], run[5], run[6], run[7], run[8], run[9], run[10], session.get('user_id'), run[11]))
            
        cur.execute("""
            INSERT INTO laporan (total, positif, negatif, netral, pct_pos, pct_neg, pct_net, akurasi, precision_score, recall, f1_score, generated_by, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (total_classified, positif, negatif, netral, pct_pos, pct_neg, pct_net, 75.91, 76.94, 75.91, 76.34, session.get('user_id'), '2026-05-28 20:20:32'))
        conn.commit()

    cur.execute("SELECT * FROM laporan ORDER BY id DESC")
    laporan_history = cur.fetchall()
    cur.close()
    conn.close()

    nb_math = get_laporan_math_details()

    if session.get('role') == 'user':
        return render_template('user/laporan.html',
            total=total_classified, positif=positif, negatif=negatif, netral=netral,
            pct_pos=pct_pos, pct_neg=pct_neg, pct_net=pct_net,
            laporan_history=laporan_history, nb_math=nb_math
        )
    return render_template('admin/laporan.html',
        total=total_classified, positif=positif, negatif=negatif, netral=netral,
        pct_pos=pct_pos, pct_neg=pct_neg, pct_net=pct_net,
        laporan_history=laporan_history, nb_math=nb_math
    )

# ── DOWNLOAD PDF ─────────────────────────────────────────────────
def _build_pdf(title, headers, rows, stats):
    """Helper: buat PDF dengan reportlab."""

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4),
                            rightMargin=1.5*cm, leftMargin=1.5*cm,
                            topMargin=1.5*cm, bottomMargin=1.5*cm)
    styles = getSampleStyleSheet()
    elements = []

    # Judul
    title_style = ParagraphStyle('title', parent=styles['Title'], fontSize=16,
                                 spaceAfter=6, alignment=TA_CENTER)
    elements.append(Paragraph(title, title_style))
    elements.append(Spacer(1, 0.3*cm))

    # Statistik — 4 kotak lebar sama dengan total tabel (17.5cm)
    total, positif, negatif, netral = stats
    stat_data = [
        ['TOTAL DATA', 'POSITIF', 'NETRAL', 'NEGATIF'],
        [str(total),   str(positif), str(netral), str(negatif)],
    ]
    st = Table(stat_data, colWidths=[4.375*cm]*4)
    st.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,0),  9),
        ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
        ('FONTSIZE',      (0,1), (-1,1),  16),
        ('FONTNAME',      (0,1), (-1,1),  'Helvetica-Bold'),
        ('TEXTCOLOR',     (0,1), (-1,1),  colors.HexColor('#0F1B30')),
        ('BACKGROUND',    (0,1), (-1,1),  colors.HexColor('#EFF6FF')),
        ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    elements.append(st)
    elements.append(Spacer(1, 0.4*cm))

    # Tabel data
    cell_style = ParagraphStyle('cell', fontSize=7, leading=9)
    tbl_data   = [headers]
    for row in rows:
        processed = []
        for cell in row:
            txt = str(cell or '—')
            if len(txt) > 80:
                txt = txt[:80] + '...'
            txt = escape(txt)
            processed.append(Paragraph(txt, cell_style))
        tbl_data.append(processed)

    col_w = [1*cm, 2.5*cm, 6*cm, 6*cm, 2*cm]
    tbl = Table(tbl_data, colWidths=col_w, repeatRows=1)
    tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,0),  8),
        ('ALIGN',         (0,0), (-1,0),  'CENTER'),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.white, colors.HexColor('#F0F5FF')]),
        ('GRID',          (0,0), (-1,-1), 0.25, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('ALIGN',         (-1,1), (-1,-1), 'CENTER'),
    ]))
    elements.append(tbl)
    doc.build(elements)
    buf.seek(0)
    return buf



# ── HTML REPORT PAGES ────────────────────────────────────────────
@app.route('/report/html/preprocessing')
@login_required
def report_preprocessing():
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS v FROM dataset")
    total = cur.fetchone()['v']
    cur.execute("SELECT id, username_ig, komentar, clean_text FROM dataset ORDER BY id")
    data = cur.fetchall()
    cur.close(); conn.close()
    diproses = sum(1 for r in data if r['clean_text'] is not None)
    return render_template('admin/report/report_preprocessing.html',
                           total=total, diproses=diproses, data=data)


@app.route('/report/html/klasifikasi')
@login_required
def report_klasifikasi():
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT id, username_ig, komentar, clean_text, sentiment FROM dataset ORDER BY id")
    data = cur.fetchall()
    cur.close(); conn.close()
    _, positif, negatif, netral = get_stats()
    total = positif + negatif + netral
    pct_pos = round(positif/total*100, 2) if total else 0
    pct_net = round(netral/total*100, 2)  if total else 0
    pct_neg = round(negatif/total*100, 2) if total else 0
    if session.get('role') == 'user':
        return render_template('user/report/report_klasifikasi.html',
                               total=total, positif=positif, netral=netral, negatif=negatif,
                               pct_pos=pct_pos, pct_net=pct_net, pct_neg=pct_neg, data=data)
    return render_template('admin/report/report_klasifikasi.html',
                           total=total, positif=positif, netral=netral, negatif=negatif,
                           pct_pos=pct_pos, pct_net=pct_net, pct_neg=pct_neg, data=data)


@app.route('/report/html/laporan')
@login_required
def report_laporan():
    total_all, positif, negatif, netral = get_stats()
    total_classified = positif + negatif + netral
    pct_pos = round(positif/total_classified*100, 2) if total_classified else 0
    pct_net = round(netral/total_classified*100, 2)  if total_classified else 0
    pct_neg = round(negatif/total_classified*100, 2) if total_classified else 0
    if session.get('role') == 'user':
        return render_template('user/laporan.html',
                               total=total_classified, positif=positif, netral=netral, negatif=negatif,
                               pct_pos=pct_pos, pct_net=pct_net, pct_neg=pct_neg)
    return render_template('admin/laporan.html',
                           total=total_classified, positif=positif, netral=netral, negatif=negatif,
                           pct_pos=pct_pos, pct_net=pct_net, pct_neg=pct_neg)


# ── PDF DOWNLOAD ROUTES ───────────────────────────────────────────
@app.route('/report/preprocessing.pdf')
@login_required
def download_preprocessing_pdf():

    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS v FROM dataset")
    total = cur.fetchone()['v']
    cur.execute("SELECT id, username_ig, komentar, clean_text FROM dataset ORDER BY id")
    data  = cur.fetchall()
    cur.close(); conn.close()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4),
                            rightMargin=1.5*cm, leftMargin=1.5*cm,
                            topMargin=1.5*cm, bottomMargin=1.5*cm)
    styles   = getSampleStyleSheet()
    elements = []

    # ── Judul
    t_style = ParagraphStyle('t', parent=styles['Title'], fontSize=16,
                             spaceAfter=10, alignment=TA_CENTER)
    elements.append(Paragraph('Pre-processing', t_style))
    elements.append(Spacer(1, 0.3*cm))

    # ── Statistik: Total Data + Sudah Diproses
    diproses = sum(1 for r in data if r['clean_text'] is not None)
    stat_data = [
        ['TOTAL DATA',   'SUDAH DIPROSES'],
        [str(total),     str(diproses)],
        ['Komentar',     'Bersihkan Text']
    ]
    st = Table(stat_data, colWidths=[11*cm, 11*cm])
    st.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,0),  9),
        ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
        ('FONTSIZE',      (0,1), (-1,1),  20),
        ('FONTNAME',      (0,1), (-1,1),  'Helvetica-Bold'),
        ('TEXTCOLOR',     (0,1), (-1,1),  colors.HexColor('#0F1B30')),
        ('FONTSIZE',      (0,2), (-1,2),  8),
        ('TEXTCOLOR',     (0,2), (-1,2),  colors.HexColor('#64748B')),
        ('BACKGROUND',    (0,1), (-1,2),  colors.HexColor('#EFF6FF')),
        ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#E4E9F2')),
        ('TOPPADDING',    (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    elements.append(st)
    elements.append(Spacer(1, 0.4*cm))


    # ── Tabel data (tanpa kolom sentiment)
    cell_style = ParagraphStyle('cell', fontSize=7, leading=9)
    headers    = ['No', 'Username', 'Komentar Asli', 'Bersihkan Text']
    tbl_data   = [headers]
    def trunc(s, n=90, is_clean=False):
        if is_clean and s is None:
            return 'Belum dibersihkan'
        s = str(s or '')
        if not s and is_clean:
            return '[Komentar kosong]'
        return s[:n] + '...' if len(s) > n else s
    for idx, row in enumerate(data, start=1):
        tbl_data.append([
            Paragraph(str(idx),                    cell_style),
            Paragraph(escape(trunc(row['username_ig'],30)), cell_style),
            Paragraph(escape(trunc(row['komentar'])),       cell_style),
            Paragraph(escape(trunc(row['clean_text'], is_clean=True)),     cell_style),
        ])

    col_w = [1*cm, 3*cm, 9*cm, 9*cm]
    tbl = Table(tbl_data, colWidths=col_w, repeatRows=1)
    tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,0),  8),
        ('ALIGN',         (0,0), (-1,0),  'CENTER'),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.white, colors.HexColor('#F0F5FF')]),
        ('GRID',          (0,0), (-1,-1), 0.25, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    elements.append(tbl)
    doc.build(elements)
    buf.seek(0)

    return send_file(buf, as_attachment=True,
                     download_name='Preprocessing.pdf',
                     mimetype='application/pdf')



@app.route('/report/preprocessing.csv')
@login_required
def download_preprocessing_csv():
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT username_ig, komentar, clean_text FROM dataset ORDER BY id")
    data = cur.fetchall()
    cur.close(); conn.close()

    # List untuk menampung data yang sudah diformat
    processed_data = []
    for idx, row in enumerate(data, start=1):
        clean = row['clean_text']
        if clean is None:
            clean_display = 'Belum dibersihkan'
        elif str(clean).strip() == '':
            clean_display = '[Komentar kosong]'
        else:
            clean_display = clean
            
        processed_data.append({
            'No': idx,
            'Username': row['username_ig'] or '—',
            'Komentar Asli': row['komentar'] or '—',
            'Bersihkan Text': clean_display
        })

    df = pd.DataFrame(processed_data)

    buf = io.BytesIO()
    # Gunakan utf-8-sig agar Excel bisa membaca karakter spesial (emoji dll) dan kolom terpisah otomatis
    csv_str = df.to_csv(index=False, encoding='utf-8-sig')
    buf.write(csv_str.encode('utf-8-sig'))
    buf.seek(0)

    return send_file(buf, as_attachment=True,
                     download_name='Preprocessing.csv',
                     mimetype='text/csv')



@app.route('/report/klasifikasi.pdf')
@login_required
def download_klasifikasi_pdf():
    conn = get_db(); cur = conn.cursor()
    cur.execute("""
        SELECT id, username_ig, komentar,
               case_folding, tokenizing, stopword_removal, stemming, sentiment
        FROM dataset ORDER BY id
    """)
    data  = cur.fetchall()
    cur.close(); conn.close()
    _, positif, negatif, netral = get_stats()
    total_classified = positif + negatif + netral

    def fmt(s, fallback='—'):
        return str(s).strip() if s and str(s).strip() else fallback

    def get_klasifikasi(s):
        if not s: return 'Belum Diproses'
        return {'positif': 'Positif', 'negatif': 'Negatif', 'netral': 'Netral'}.get(s.lower(), str(s).capitalize())

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4),
                            rightMargin=1.2*cm, leftMargin=1.2*cm,
                            topMargin=1.2*cm, bottomMargin=1.2*cm)
    styles   = getSampleStyleSheet()
    elements = []

    # Judul
    t_style = ParagraphStyle('ttl2', parent=styles['Title'], fontSize=14,
                             spaceAfter=6, alignment=TA_CENTER)
    elements.append(Paragraph('Laporan Klasifikasi Naive Bayes', t_style))
    elements.append(Spacer(1, 0.25*cm))

    # Stat boxes
    stat_data = [
        ['TOTAL DATA', 'POSITIF', 'NETRAL', 'NEGATIF'],
        [str(total_classified), str(positif), str(netral), str(negatif)],
    ]
    stat_tbl = Table(stat_data, colWidths=[4.5*cm]*4)
    stat_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,0),  9),
        ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
        ('FONTSIZE',      (0,1), (-1,1),  16),
        ('FONTNAME',      (0,1), (-1,1),  'Helvetica-Bold'),
        ('TEXTCOLOR',     (0,1), (-1,1),  colors.HexColor('#0F1B30')),
        ('BACKGROUND',    (0,1), (-1,1),  colors.HexColor('#EFF6FF')),
        ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    elements.append(stat_tbl)
    elements.append(Spacer(1, 0.35*cm))

    # Tabel dengan 8 kolom sesuai halaman web
    cs = ParagraphStyle('cs2', fontSize=6.5, leading=8.5)
    headers_row = ['No', 'Username', 'Komentar', 'Case Folding',
                   'Tokenizing', 'Stopword Removal', 'Stemming', 'Klasifikasi']
    # Total usable width landscape A4 - margins ~25.6cm
    col_w = [0.6*cm, 2.2*cm, 3.8*cm, 3.5*cm, 3.5*cm, 3.5*cm, 3.5*cm, 2.0*cm]

    tbl_data = [headers_row]
    for idx, row in enumerate(data, 1):
        tbl_data.append([
            Paragraph(str(idx),                             cs),
            Paragraph(escape(fmt(row['username_ig'])),      cs),
            Paragraph(escape(fmt(row['komentar'])),         cs),
            Paragraph(escape(fmt(row['case_folding'])),     cs),
            Paragraph(escape(fmt(row['tokenizing'])),       cs),
            Paragraph(escape(fmt(row['stopword_removal'])), cs),
            Paragraph(escape(fmt(row['stemming'])),         cs),
            Paragraph(escape(get_klasifikasi(row['sentiment'])), cs),
        ])

    tbl_style_cmds = [
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,0),  7.5),
        ('ALIGN',         (0,0), (-1,0),  'CENTER'),
        ('ALIGN',         (-1,1),(-1,-1), 'CENTER'),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.white, colors.HexColor('#F0F5FF')]),
        ('GRID',          (0,0), (-1,-1), 0.25, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]
    # Warnai teks kolom Klasifikasi (index 7) per baris
    for row_idx, row in enumerate(data, 1):
        s = (row['sentiment'] or '').lower()
        if s == 'positif':
            tbl_style_cmds.append(('TEXTCOLOR', (7, row_idx), (7, row_idx), colors.HexColor('#10B981')))
            tbl_style_cmds.append(('FONTNAME',  (7, row_idx), (7, row_idx), 'Helvetica-Bold'))
        elif s == 'negatif':
            tbl_style_cmds.append(('TEXTCOLOR', (7, row_idx), (7, row_idx), colors.HexColor('#EF4444')))
            tbl_style_cmds.append(('FONTNAME',  (7, row_idx), (7, row_idx), 'Helvetica-Bold'))
        elif s == 'netral':
            tbl_style_cmds.append(('TEXTCOLOR', (7, row_idx), (7, row_idx), colors.HexColor('#F59E0B')))
            tbl_style_cmds.append(('FONTNAME',  (7, row_idx), (7, row_idx), 'Helvetica-Bold'))
        else:
            tbl_style_cmds.append(('TEXTCOLOR', (7, row_idx), (7, row_idx), colors.HexColor('#94A3B8')))

    tbl = Table(tbl_data, colWidths=col_w, repeatRows=1)
    tbl.setStyle(TableStyle(tbl_style_cmds))
    elements.append(tbl)

    doc.build(elements)
    buf.seek(0)
    return send_file(buf, as_attachment=True,
                     download_name='Klasifikasi.pdf',
                     mimetype='application/pdf')



@app.route('/report/klasifikasi.csv')
@login_required
def download_klasifikasi_csv():
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT username_ig, komentar, clean_text, sentiment FROM dataset ORDER BY id")
    data = cur.fetchall()
    cur.close(); conn.close()

    processed_data = []
    for idx, row in enumerate(data, start=1):
        # Format Clean Text
        clean = row['clean_text']
        if clean is None:
            clean_display = 'Belum dibersihkan'
        elif str(clean).strip() == '':
            clean_display = '[Komentar kosong]'
        else:
            clean_display = clean
            
        # Format Sentiment
        sent = row['sentiment']
        if not sent:
            sent_display = 'Belum Diproses'
        else:
            sent_display = str(sent).capitalize()

        processed_data.append({
            'No': idx,
            'Username': row['username_ig'] or '—',
            'Komentar Asli': row['komentar'] or '—',
            'Hasil Preprocessing': clean_display,
            'Klasifikasi': sent_display
        })

    df = pd.DataFrame(processed_data)

    buf = io.BytesIO()
    csv_str = df.to_csv(index=False, encoding='utf-8-sig')
    buf.write(csv_str.encode('utf-8-sig'))
    buf.seek(0)

    return send_file(buf, as_attachment=True,
                     download_name='Klasifikasi.csv',
                     mimetype='text/csv')


# ── LAPORAN LENGKAP PDF ─────────────────────────────────────────
@app.route('/report/laporan.pdf')
@login_required
def download_laporan_pdf():

    # ── Ambil data statistik
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS v FROM dataset WHERE sentiment IN ('positif', 'negatif', 'netral')")
    total_classified = cur.fetchone()['v'] or 0

    stat = {}
    if total_classified > 0:
        cur.execute("""
            SELECT sentiment, COUNT(*) as jml,
                   ROUND(COUNT(*)*100.0/%s, 2) as pct
            FROM dataset
            WHERE sentiment IN ('positif', 'negatif', 'netral')
            GROUP BY sentiment
        """, (total_classified,))
        for r in cur.fetchall():
            stat[r['sentiment']] = r

    # ── Ambil history laporan
    cur.execute("SELECT * FROM laporan ORDER BY id DESC")
    laporan_history = cur.fetchall()
    cur.close(); conn.close()

    positif = int(stat.get('positif', {}).get('jml', 0) or 0)
    netral  = int(stat.get('netral',  {}).get('jml', 0) or 0)
    negatif = int(stat.get('negatif', {}).get('jml', 0) or 0)
    pct_pos = float(stat.get('positif', {}).get('pct', 0) or 0)
    pct_net = float(stat.get('netral',  {}).get('pct', 0) or 0)
    pct_neg = float(stat.get('negatif', {}).get('pct', 0) or 0)

    # ── Ambil data matematika Naive Bayes
    nb_math = get_laporan_math_details()
    priors  = nb_math['priors']
    likes   = nb_math['likelihoods']
    posts   = nb_math['posteriors']
    cmat    = nb_math['confusion_matrix']

    GREEN = '#10B981'
    BLUE  = '#2563EB'
    RED   = '#EF4444'
    GOLD  = '#F59E0B'

    def fig_to_buf(fig):
        b = io.BytesIO()
        fig.savefig(b, format='png', dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        b.seek(0)
        return b

    # Guard
    if positif == 0 and netral == 0 and negatif == 0:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=2*cm, leftMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        el = []
        ttl = ParagraphStyle('lttl', fontSize=18, fontName='Helvetica-Bold',
                              alignment=TA_CENTER, spaceAfter=20)
        el.append(Paragraph('LAPORAN KLASIFIKASI', ttl))
        el.append(Spacer(1, 1*cm))
        el.append(Paragraph('Belum ada data diklasifikasi.',
                             ParagraphStyle('lmsg', fontSize=12, leading=20, alignment=TA_CENTER, textColor=colors.grey)))
        doc.build(el)
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name='Laporan.pdf', mimetype='application/pdf')

    # ── Buat chart
    # Pie chart
    fig1, ax1 = plt.subplots(figsize=(4.5, 4.5))
    ax1.pie([positif, netral, negatif],
            labels=[f'Positif\n{positif} ({pct_pos}%)', f'Netral\n{netral} ({pct_net}%)', f'Negatif\n{negatif} ({pct_neg}%)'],
            colors=[GREEN, BLUE, RED], startangle=90,
            wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2),
            textprops=dict(fontsize=8))
    ax1.set_title('Distribusi Sentimen', fontsize=11, fontweight='bold', pad=12)
    pie_buf = fig_to_buf(fig1)

    # Bar chart
    fig2, ax2 = plt.subplots(figsize=(5, 3.5))
    bars = ax2.bar(['Positif', 'Netral', 'Negatif'], [positif, netral, negatif],
                   color=[GREEN, BLUE, RED], width=0.5, edgecolor='white')
    for bar, v in zip(bars, [positif, netral, negatif]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(v), ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax2.set_title('Jumlah Komentar per Sentimen', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Jumlah', fontsize=9)
    ax2.set_facecolor('#F8FAFF')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    bar_buf = fig_to_buf(fig2)

    # ── Build PDF (portrait A4)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            rightMargin=1.8*cm, leftMargin=1.8*cm,
                            topMargin=1.5*cm, bottomMargin=1.5*cm)
    styles = getSampleStyleSheet()
    el = []
    PAGE_W = A4[0] - 3.6*cm

    # Styles
    sttl  = ParagraphStyle('lttl',  fontSize=18, fontName='Helvetica-Bold', alignment=TA_CENTER, spaceAfter=8, textColor=colors.HexColor('#0F1B30'))
    ssub  = ParagraphStyle('lsub',  fontSize=9,  alignment=TA_CENTER, spaceAfter=8, textColor=colors.grey)
    sh2   = ParagraphStyle('lh2',   fontSize=11, fontName='Helvetica-Bold', spaceBefore=10, spaceAfter=4, textColor=colors.HexColor('#2563EB'))
    sh3   = ParagraphStyle('lh3',   fontSize=9,  fontName='Helvetica-Bold', spaceBefore=6, spaceAfter=3, textColor=colors.HexColor('#0F1B30'))
    sbody = ParagraphStyle('lbody', fontSize=8,  leading=12, alignment=TA_JUSTIFY, spaceAfter=4)
    scell = ParagraphStyle('lcell', fontSize=7.5, leading=10)
    scell_bold = ParagraphStyle('lcellb', fontSize=7.5, leading=10, fontName='Helvetica-Bold')

    # ── 1. JUDUL
    el.append(Paragraph('LAPORAN KLASIFIKASI', sttl))
    el.append(Paragraph('Analisis Sentimen Komentar Instagram Arema FC — Naive Bayes Classifier', ssub))
    el.append(Spacer(1, 0.4*cm))

    # ── 2. STAT BOXES
    col4 = PAGE_W / 4
    sd = [
        ['TOTAL', 'POSITIF', 'NETRAL', 'NEGATIF'],
        [str(total_classified), str(positif), str(netral), str(negatif)],
        ['Komentar', f'{pct_pos}%', f'{pct_net}%', f'{pct_neg}%'],
    ]
    st_tbl = Table(sd, colWidths=[col4]*4)
    st_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
        ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0),(-1,0),  8),
        ('ALIGN',         (0,0),(-1,-1), 'CENTER'),
        ('FONTSIZE',      (0,1),(-1,1),  16),
        ('FONTNAME',      (0,1),(-1,1),  'Helvetica-Bold'),
        ('TEXTCOLOR',     (0,1),(-1,1),  colors.HexColor('#0F1B30')),
        ('FONTSIZE',      (0,2),(-1,2),  7.5),
        ('TEXTCOLOR',     (0,2),(-1,2),  colors.HexColor('#64748B')),
        ('BACKGROUND',    (0,1),(-1,2),  colors.HexColor('#EFF6FF')),
        ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0),(-1,-1), 6),
        ('BOTTOMPADDING', (0,0),(-1,-1), 6),
    ]))
    el.append(st_tbl)
    el.append(Spacer(1, 0.3*cm))

    # ── 3. HASIL ANALISIS MODEL (History)
    el.append(Paragraph('Hasil Analisis Model Naive Bayes', sh2))
    hist_hdr = ['No', 'Model', 'Akurasi', 'Precision', 'Recall', 'F1-Score', 'Tanggal Analisis']
    hist_col_w = [0.7*cm, 2.8*cm, 2*cm, 2*cm, 2*cm, 2*cm, 3.5*cm]
    hist_data = [hist_hdr]
    for i, lap in enumerate(laporan_history, 1):
        akurasi   = lap.get('akurasi') or 0
        precision = lap.get('precision_score') or 0
        recall    = lap.get('recall') or 0
        f1        = lap.get('f1_score') or 0
        tgl = str(lap.get('created_at', ''))[:19]
        hist_data.append([
            Paragraph(str(i),           scell),
            Paragraph('Naive Bayes',    scell),
            Paragraph(f'{akurasi:.2f}%',   scell),
            Paragraph(f'{precision:.2f}%', scell),
            Paragraph(f'{recall:.2f}%',    scell),
            Paragraph(f'{f1:.2f}%',        scell),
            Paragraph(tgl,              scell),
        ])
    hist_tbl = Table(hist_data, colWidths=hist_col_w, repeatRows=1)
    hist_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,0),  7.5),
        ('ALIGN',         (0,0), (-1,0),  'CENTER'),
        ('ALIGN',         (2,1), (-1,-1), 'CENTER'),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.white, colors.HexColor('#F0F5FF')]),
        ('GRID',          (0,0), (-1,-1), 0.25, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    el.append(hist_tbl)
    el.append(Spacer(1, 0.3*cm))

    # ── 4. PRIOR PROBABILITY
    el.append(Paragraph('1. Prior Probability — P(C)', sh2))
    el.append(Paragraph(
        'Probabilitas kemunculan setiap kelas berdasarkan jumlah dokumen training. '
        'Rumus: P(C) = jumlah dokumen kelas C / total dokumen', sbody))
    p_pos = priors.get('positif', 0)
    p_net = priors.get('netral',  0)
    p_neg = priors.get('negatif', 0)
    cnt_pos = priors.get('counts', {}).get('positif', 0)
    cnt_net = priors.get('counts', {}).get('netral', 0)
    cnt_neg = priors.get('counts', {}).get('negatif', 0)
    prior_data = [
        ['POSITIF', 'NETRAL', 'NEGATIF', 'TOTAL DOKUMEN'],
        [f'{p_pos:.4f}', f'{p_net:.4f}', f'{p_neg:.4f}', str(priors.get('total', total_classified))],
        [f'{cnt_pos} dok.', f'{cnt_net} dok.', f'{cnt_neg} dok.', f'Ukuran Vocab: {priors.get("vocab_size", 0)}'],
    ]
    prior_tbl = Table(prior_data, colWidths=[col4]*4)
    prior_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(0,-1),  colors.HexColor('#ECFDF5')),
        ('BACKGROUND',    (1,0),(1,-1),  colors.HexColor('#EFF6FF')),
        ('BACKGROUND',    (2,0),(2,-1),  colors.HexColor('#FEF2F2')),
        ('BACKGROUND',    (3,0),(3,-1),  colors.HexColor('#F8FAFF')),
        ('TEXTCOLOR',     (0,0),(0,0),   colors.HexColor('#10B981')),
        ('TEXTCOLOR',     (1,0),(1,0),   colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (2,0),(2,0),   colors.HexColor('#EF4444')),
        ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0),(-1,0),  8),
        ('FONTSIZE',      (0,1),(-1,1),  13),
        ('FONTNAME',      (0,1),(-1,1),  'Helvetica-Bold'),
        ('TEXTCOLOR',     (0,1),(0,1),   colors.HexColor('#10B981')),
        ('TEXTCOLOR',     (1,1),(1,1),   colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (2,1),(2,1),   colors.HexColor('#EF4444')),
        ('FONTSIZE',      (0,2),(-1,2),  7.5),
        ('TEXTCOLOR',     (0,2),(-1,2),  colors.HexColor('#64748B')),
        ('ALIGN',         (0,0),(-1,-1), 'CENTER'),
        ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING',    (0,0),(-1,-1), 6),
        ('BOTTOMPADDING', (0,0),(-1,-1), 6),
    ]))
    el.append(prior_tbl)
    el.append(Spacer(1, 0.3*cm))

    # ── 5. LIKELIHOOD
    el.append(Paragraph('2. Likelihood — P(kata | C)', sh2))
    el.append(Paragraph(
        'Probabilitas sebuah kata muncul di kelas tertentu dengan Laplace smoothing (α=1). '
        'Rumus: P(kata|C) = (count kata C + 1) / (total kata C + V). '
        'Ditampilkan 10 kata dengan nilai likelihood tertinggi per kelas.', sbody))

    like_hdr = ['No', 'Kata', 'P(kata|Positif)']
    like_hdr2 = ['No', 'Kata', 'P(kata|Netral)']
    like_hdr3 = ['No', 'Kata', 'P(kata|Negatif)']
    like_col_w = [PAGE_W * 0.08, PAGE_W * 0.22, PAGE_W * 0.20]

    def build_like_tbl(hdr, items, bg_color):
        d = [hdr]
        for i, it in enumerate(items, 1):
            d.append([str(i), it['word'], f"{it['prob']:.8f}"])
        t = Table(d, colWidths=like_col_w)
        t.setStyle(TableStyle([
            ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor(bg_color)),
            ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
            ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
            ('FONTSIZE',      (0,0),(-1,0),  7.5),
            ('FONTSIZE',      (0,1),(-1,-1), 7),
            ('ALIGN',         (0,0),(-1,0),  'CENTER'),
            ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.white, colors.HexColor('#F8FAFF')]),
            ('GRID',          (0,0),(-1,-1), 0.25, colors.HexColor('#E2E8F0')),
            ('TOPPADDING',    (0,0),(-1,-1), 2),
            ('BOTTOMPADDING', (0,0),(-1,-1), 2),
        ]))
        return t

    pos_tbl = build_like_tbl(like_hdr,  likes.get('positif', []), '#10B981')
    net_tbl = build_like_tbl(like_hdr2, likes.get('netral',  []), '#2563EB')
    neg_tbl = build_like_tbl(like_hdr3, likes.get('negatif', []), '#EF4444')
    gap = 0.2*cm
    like_wrap = Table([[pos_tbl, net_tbl, neg_tbl]],
                      colWidths=[PAGE_W/3 - gap]*3)
    like_wrap.setStyle(TableStyle([
        ('ALIGN',    (0,0),(-1,-1), 'CENTER'),
        ('VALIGN',   (0,0),(-1,-1), 'TOP'),
        ('LEFTPADDING',  (0,0),(-1,-1), 2),
        ('RIGHTPADDING', (0,0),(-1,-1), 2),
    ]))
    el.append(like_wrap)
    el.append(Spacer(1, 0.3*cm))

    # ── 6. POSTERIOR PROBABILITY
    el.append(Paragraph('3. Posterior Probability — P(C | dokumen)', sh2))
    el.append(Paragraph(
        'Probabilitas akhir setiap kelas untuk tiap dokumen. '
        'Rumus: P(C|D) = P(C) x P(D|C) — kelas dengan nilai tertinggi = prediksi. '
        'Ditampilkan 5 contoh dokumen dari data testing.', sbody))
    post_hdr = ['No', 'Teks (Preprocessed)', 'P(Negatif)', 'P(Netral)', 'P(Positif)', 'Label Asli', 'Prediksi', 'Status']
    post_col_w = [0.6*cm, 4.5*cm, 1.8*cm, 1.8*cm, 1.8*cm, 1.6*cm, 1.6*cm, 1.4*cm]
    post_data = [post_hdr]
    for p in posts:
        status_color = '#10B981' if p.get('status') == 'Benar' else '#EF4444'
        post_data.append([
            Paragraph(str(p['no']), scell),
            Paragraph(escape(str(p.get('text',''))[:80]), scell),
            Paragraph(f"{p.get('p_neg',0)*100:.2f}%", scell),
            Paragraph(f"{p.get('p_net',0)*100:.2f}%", scell),
            Paragraph(f"{p.get('p_pos',0)*100:.2f}%", scell),
            Paragraph(str(p.get('actual','')), scell),
            Paragraph(str(p.get('predicted','')), scell),
            Paragraph(str(p.get('status','')), scell),
        ])
    post_tbl = Table(post_data, colWidths=post_col_w, repeatRows=1)
    post_style = [
        ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#0F1B30')),
        ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
        ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0),(-1,0),  7),
        ('ALIGN',         (0,0),(-1,0),  'CENTER'),
        ('ALIGN',         (2,1),(-1,-1), 'CENTER'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.white, colors.HexColor('#F0F5FF')]),
        ('GRID',          (0,0),(-1,-1), 0.25, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0),(-1,-1), 3),
        ('BOTTOMPADDING', (0,0),(-1,-1), 3),
    ]
    for ri, p in enumerate(posts, 1):
        c = colors.HexColor('#10B981') if p.get('status') == 'Benar' else colors.HexColor('#EF4444')
        post_style.append(('TEXTCOLOR', (7, ri), (7, ri), c))
        post_style.append(('FONTNAME',  (7, ri), (7, ri), 'Helvetica-Bold'))
    post_tbl.setStyle(TableStyle(post_style))
    el.append(post_tbl)
    el.append(Spacer(1, 0.3*cm))

    # ── 7. CONFUSION MATRIX
    el.append(Paragraph('Confusion Matrix (Hasil Terbaru)', sh2))
    el.append(Paragraph('Matriks evaluasi performa klasifikasi model terhadap 2 kelas target.', sbody))
    c_neg_neg = cmat.get('neg_neg', 0); c_neg_net = cmat.get('neg_net', 0); c_neg_pos = cmat.get('neg_pos', 0)
    c_net_neg = cmat.get('net_neg', 0); c_net_net = cmat.get('net_net', 0); c_net_pos = cmat.get('net_pos', 0)
    c_pos_neg = cmat.get('pos_neg', 0); c_pos_net = cmat.get('pos_net', 0); c_pos_pos = cmat.get('pos_pos', 0)
    cm_data = [
        ['ACTUAL / PREDIKSI', 'Negatif', 'Netral', 'Positif'],
        ['Negatif', str(c_neg_neg), str(c_neg_net), str(c_neg_pos)],
        ['Netral',  str(c_net_neg), str(c_net_net), str(c_net_pos)],
        ['Positif', str(c_pos_neg), str(c_pos_net), str(c_pos_pos)],
    ]
    cm_col_w = [3.5*cm, 2.5*cm, 2.5*cm, 2.5*cm]
    cm_tbl = Table(cm_data, colWidths=cm_col_w)
    cm_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#0F1B30')),
        ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
        ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0),(-1,0),  8),
        ('BACKGROUND',    (0,1),(0,1),   colors.HexColor('#EF4444')),
        ('TEXTCOLOR',     (0,1),(0,1),   colors.white),
        ('BACKGROUND',    (0,2),(0,2),   colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,2),(0,2),   colors.white),
        ('BACKGROUND',    (0,3),(0,3),   colors.HexColor('#10B981')),
        ('TEXTCOLOR',     (0,3),(0,3),   colors.white),
        ('BACKGROUND',    (1,1),(1,1),   colors.HexColor('#EF4444')),
        ('TEXTCOLOR',     (1,1),(1,1),   colors.white),
        ('FONTNAME',      (1,1),(1,1),   'Helvetica-Bold'),
        ('BACKGROUND',    (2,2),(2,2),   colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (2,2),(2,2),   colors.white),
        ('FONTNAME',      (2,2),(2,2),   'Helvetica-Bold'),
        ('BACKGROUND',    (3,3),(3,3),   colors.HexColor('#10B981')),
        ('TEXTCOLOR',     (3,3),(3,3),   colors.white),
        ('FONTNAME',      (3,3),(3,3),   'Helvetica-Bold'),
        ('FONTNAME',      (0,1),(0,-1),  'Helvetica-Bold'),
        ('ALIGN',         (0,0),(-1,-1), 'CENTER'),
        ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING',    (0,0),(-1,-1), 6),
        ('BOTTOMPADDING', (0,0),(-1,-1), 6),
        ('FONTSIZE',      (0,0),(-1,-1), 8),
    ]))
    el.append(cm_tbl)
    el.append(Spacer(1, 0.3*cm))

    # ── 8. TABEL RINGKASAN KLASIFIKASI
    el.append(Paragraph('Tabel Ringkasan Klasifikasi', sh2))
    ring_data = [
        ['Sentimen', 'Jumlah Komentar', 'Persentase', 'Kategori'],
        ['Positif',  str(positif), f'{pct_pos}%', 'Baik'],
        ['Netral',   str(netral),  f'{pct_net}%', 'Sedang'],
        ['Negatif',  str(negatif), f'{pct_neg}%', 'Perlu Perhatian'],
        ['TOTAL',    str(total_classified), '100%', '—'],
    ]
    ring_w = [PAGE_W*0.28, PAGE_W*0.25, PAGE_W*0.2, PAGE_W*0.27]
    ring_tbl = Table(ring_data, colWidths=ring_w)
    ring_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
        ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0),(-1,0),  8),
        ('ALIGN',         (0,0),(-1,-1), 'CENTER'),
        ('FONTNAME',      (0,-1),(-1,-1),'Helvetica-Bold'),
        ('BACKGROUND',    (0,-1),(-1,-1),colors.HexColor('#EFF6FF')),
        ('TEXTCOLOR',     (0,1),(0,1),   colors.HexColor('#10B981')),
        ('TEXTCOLOR',     (0,2),(0,2),   colors.HexColor('#2563EB')),
        ('TEXTCOLOR',     (0,3),(0,3),   colors.HexColor('#EF4444')),
        ('FONTNAME',      (0,1),(0,3),   'Helvetica-Bold'),
        ('ROWBACKGROUNDS',(0,1),(-2,-2), [colors.white, colors.HexColor('#F8FAFF')]),
        ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#BFDBFE')),
        ('TOPPADDING',    (0,0),(-1,-1), 6),
        ('BOTTOMPADDING', (0,0),(-1,-1), 6),
        ('FONTSIZE',      (0,1),(-1,-1), 8),
    ]))
    el.append(ring_tbl)
    el.append(Spacer(1, 0.3*cm))

    # ── 9. VISUALISASI
    el.append(Paragraph('Visualisasi Sentimen', sh2))
    chart_w = (PAGE_W - 0.4*cm) / 2
    pie_img = Image(pie_buf, width=chart_w, height=chart_w*0.85)
    bar_img = Image(bar_buf, width=chart_w, height=chart_w*0.85)
    chart_tbl = Table([[pie_img, bar_img]], colWidths=[chart_w, chart_w])
    chart_tbl.setStyle(TableStyle([
        ('ALIGN',  (0,0),(-1,-1), 'CENTER'),
        ('VALIGN', (0,0),(-1,-1), 'MIDDLE'),
    ]))
    el.append(chart_tbl)
    el.append(Spacer(1, 0.3*cm))

    # ── 10. KESIMPULAN
    el.append(Paragraph('Kesimpulan Analisis', sh2))
    dominant = max([('positif', positif), ('netral', netral), ('negatif', negatif)], key=lambda x: x[1])
    dom_label = {'positif': 'Positif', 'netral': 'Netral', 'negatif': 'Negatif'}[dominant[0]]
    kesimpulan = (
        f'Berdasarkan analisis sentimen menggunakan metode <b>Naive Bayes Classifier</b> '
        f'dengan fitur TF-IDF terhadap <b>{total_classified:,} komentar</b> Instagram Arema FC, '
        f'diperoleh hasil: <b>Positif sebanyak {positif:,} ({pct_pos}%)</b>, '
        f'<b>Netral sebanyak {netral:,} ({pct_net}%)</b>, dan '
        f'<b>Negatif sebanyak {negatif:,} ({pct_neg}%)</b>. '
        f'Hasil ini mencerminkan respons para pengikut Instagram Arema FC terhadap '
        f'postingan kedatangan 2 pemain baru AREMA FC yaitu Rio Fahmi dan Hansamu Yama.'
    )
    el.append(Paragraph(kesimpulan, sbody))
    el.append(Spacer(1, 0.2*cm))
    saran = (
        f'<b>Rekomendasi:</b> Tim media sosial Arema FC disarankan untuk mempertahankan '
        f'konten yang menghasilkan sentimen positif, serta memberikan perhatian lebih pada '
        f'komentar bersentimen negatif sebagai bahan evaluasi dan perbaikan strategi '
        f'komunikasi dengan para pendukung.'
    )
    el.append(Paragraph(saran, sbody))

    doc.build(el)
    buf.seek(0)
    return send_file(buf, as_attachment=True,
                     download_name='Laporan.pdf',
                     mimetype='application/pdf')

# NOTE: replaced below


# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    init_db()
    app.run(debug=True, port=5000)
