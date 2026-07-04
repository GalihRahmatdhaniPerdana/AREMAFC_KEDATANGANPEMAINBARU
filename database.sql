-- DATABASE: Analisis Sentimen Komentar Instagram Arema FC
CREATE DATABASE IF NOT EXISTS arema_sentimen
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE arema_sentimen;


-- ############################################################
-- BAGIAN 1: ROLE ADMIN
-- ############################################################

-- 1. TABEL ADMINS
CREATE TABLE IF NOT EXISTS admins (
    id          INT           NOT NULL AUTO_INCREMENT,
    username    VARCHAR(100)  NOT NULL,
    email       VARCHAR(100)  NOT NULL UNIQUE,
    password    VARCHAR(255)  NOT NULL,
    created_at  TIMESTAMP     DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 2. TABEL DATASET  [Menu: Upload Dataset]
CREATE TABLE IF NOT EXISTS dataset (
    id          INT           NOT NULL AUTO_INCREMENT,
    username_ig VARCHAR(100)  DEFAULT NULL,
    komentar    TEXT          DEFAULT NULL,
    waktu       VARCHAR(50)   DEFAULT NULL,
    tipe        VARCHAR(50)   DEFAULT NULL,
    uploaded_by INT           DEFAULT NULL,
    uploaded_at TIMESTAMP     DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    FOREIGN KEY (uploaded_by) REFERENCES admins(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 3. TABEL PREPROCESSING  [Menu: Preprocessing]
CREATE TABLE IF NOT EXISTS preprocessing (
    id           INT           NOT NULL AUTO_INCREMENT,
    dataset_id   INT           NOT NULL,
    clean_text   TEXT          DEFAULT NULL,
    processed_by INT           DEFAULT NULL,
    processed_at TIMESTAMP     DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    FOREIGN KEY (dataset_id)   REFERENCES dataset(id) ON DELETE CASCADE,
    FOREIGN KEY (processed_by) REFERENCES admins(id)  ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 4. TABEL KLASIFIKASI  [Menu: Klasifikasi - Admin & User VIEW]
CREATE TABLE IF NOT EXISTS klasifikasi (
    id                INT           NOT NULL AUTO_INCREMENT,
    dataset_id        INT           NOT NULL,
    preprocessing_id  INT           DEFAULT NULL,
    sentiment         VARCHAR(20)   DEFAULT NULL,
    classified_by     INT           DEFAULT NULL,
    classified_at     TIMESTAMP     DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    FOREIGN KEY (dataset_id)       REFERENCES dataset(id)       ON DELETE CASCADE,
    FOREIGN KEY (preprocessing_id) REFERENCES preprocessing(id) ON DELETE SET NULL,
    FOREIGN KEY (classified_by)    REFERENCES admins(id)        ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- 5. TABEL LAPORAN  [Menu: Laporan - Admin & User VIEW]
CREATE TABLE IF NOT EXISTS laporan (
    id           INT           NOT NULL AUTO_INCREMENT,
    total        INT           NOT NULL DEFAULT 0,
    positif      INT           NOT NULL DEFAULT 0,
    negatif      INT           NOT NULL DEFAULT 0,
    netral       INT           NOT NULL DEFAULT 0,
    pct_pos      FLOAT                  DEFAULT 0,
    pct_neg      FLOAT                  DEFAULT 0,
    pct_net      FLOAT                  DEFAULT 0,
    generated_by INT                    DEFAULT NULL,
    created_at   TIMESTAMP              DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    FOREIGN KEY (generated_by) REFERENCES admins(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;


-- ############################################################
-- BAGIAN 2: ROLE USER (PENGGUNA BIASA)
-- ############################################################

-- 1. TABEL USERS  [Menu: Setting]
CREATE TABLE IF NOT EXISTS users (
    id          INT           NOT NULL AUTO_INCREMENT,
    username    VARCHAR(100)  NOT NULL,
    email       VARCHAR(100)  NOT NULL UNIQUE,
    password    VARCHAR(255)  NOT NULL,
    created_at  TIMESTAMP     DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Akun admin default (password: admin123)
INSERT INTO admins (id, username, email, password) VALUES
(1, 'Admin', 'admin@arema.com',
 'scrypt:32768:8:1$G0JkDhoI7bq9hYxH$d1cb7afbe30dc73953a090138ff0673cf1fb6f0a1841f8ea1c010810772997eee2bf4781ca5ad62a2987d4707a10390355e49352d1d1a7d1dd85a2de8e619667');
