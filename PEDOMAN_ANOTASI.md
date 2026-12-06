# Pedoman Anotasi Sentimen (v1)

**Topik:** Komentar YouTube tentang pembatasan akun media sosial untuk anak di bawah 16 tahun (PP TUNAS / Permenkomdigi No. 9/2026).
**Dipakai oleh:** Aditya (anotator 1, semua data) dan Claude (anotator 2 buta pada subset 20%, serta pemberi saran pra-anotasi pada 80% sisanya).

## Pertanyaan inti
> **Apa sikap penulis komentar terhadap KEBIJAKAN pembatasan ini (atau pelaksanaannya)?**

Yang dilabeli adalah **sikap terhadap kebijakan**, bukan suasana hati umum. Komentar yang marah bisa saja positif jika marahnya ditujukan ke dampak media sosial dan penulisnya mendukung pembatasan.

## Label

| Label | Definisi | Ciri umum |
|---|---|---|
| **positif** | Mendukung atau menyambut pembatasan | "setuju", "akhirnya", "bagus", "harusnya dari dulu", menceritakan bahaya medsos bagi anak sebagai alasan mendukung |
| **negatif** | Menolak atau mengkritik pembatasan **atau pelaksanaannya** | "enggak setuju", "percuma", "bisa diakali", "harusnya orang tua yang ngawasin, bukan pemerintah", kritik soal verifikasi umur/privasi data |
| **netral** | Pertanyaan, informasi, atau tanpa sikap jelas | "berlaku kapan?", "Roblox termasuk?", membagikan berita/isi aturan, komentar campur yang seimbang |
| **buang** | Tidak relevan, bukan bahasa Indonesia, spam | promosi, komentar tentang presenter/video, bahasa asing penuh |

## Aturan kasus sulit

1. **Sarkasme → maksud sebenarnya.** "Mantap pak, anak-anak pasti langsung pakai akun bapaknya 👍" = **negatif** (menyindir bahwa aturan bisa diakali). Perhatikan emoji 🙄😂👍, "wkwk", tanda kutip, dan pujian berlebihan.
2. **Negasi.** "enggak setuju", "tidak efektif" = negatif. "Bukan enggak setuju, tapi..." → baca kalimat setelah "tapi".
3. **"Setuju, tapi..."** Label menurut bagian yang paling ditekankan. "Setuju, tapi pelaksanaannya pasti kacau" = **negatif** (mengkritik pelaksanaan, sesuai definisi label negatif). "Setuju banget, semoga pelaksanaannya tegas" = **positif**.
4. **Kritik ke pemerintah secara umum** yang tidak menyebut kebijakan ini ("pemerintah korup") = **buang** jika sama sekali tidak terkait, **negatif** jika jelas dikaitkan dengan kebijakan ini.
5. **Menyalahkan orang tua.** "Yang salah orang tuanya, bukan medsosnya" = **negatif** (menolak pembatasan sebagai solusi). "Orang tua juga harus ikut mengawasi, aturan ini membantu" = **positif**.
6. **Balasan (reply).** Baca kolom `komentar_induk`. Label sikap penulis balasan terhadap **kebijakan**:
   - Induk mendukung, balasan "setuju" → **positif**
   - Induk menolak, balasan "setuju" → **negatif**
   - Balasan hanya menyerang/mengejek penulis induk tanpa sikap ke kebijakan → **buang** (lihat aturan 12)
7. **Pertanyaan retoris** ("emang anak 15 tahun gak boleh belajar dari YouTube?") = **negatif**. Pertanyaan informasi ("mulai kapan?") = **netral**.
8. **Cerita pengalaman** tanpa sikap ("anak saya main TikTok tiap hari") = **netral**. Jika disertai sikap ("...makanya saya dukung") ikuti sikapnya.
9. **Ragu → netral** hanya jika memang tidak ada sikap. Jangan jadikan netral sebagai "tempat sampah" untuk komentar sulit. Tulis di kolom `catatan` jika ragu.

### Hasil kalibrasi (26 Nov 2026, 198 baris BUTA pertama, kappa awal 0,37)
10. **Sikap, bukan nada.** Keluhan tentang anak/HP/medsos yang mendukung pembatasan ("Biar ga pergaulan bebas", "bagus sih PP Tunas ini, biar bocil ga kecanduan") = **positif**, walau nadanya negatif.
11. **Minta aturan diperluas.** Tulus ("Jangan tanggung, sekalian judol pinjol pornografi juga") = **positif**. Sarkas ("Sekalian game online juga 😂") = **negatif**. "Urus judol dulu, ini gak penting" = **negatif**.
12. **Hinaan/candaan/komentar soal pembicara, konten, atau video** yang tidak menyinggung kebijakan ("Elu aja yang diblokir dari KK", "itu mah nonton YouTube bukan main Roblox") = **buang**. **Pengecualian:** pujian/terima kasih untuk video atau kreator yang mendukung dan menjelaskan PP Tunas ("Mantab Bennix lanjutkan", "Terima kasih edukasinya ustadz") = **positif**. Setuju dengan poin video yang tidak terkait kebijakan (mis. soal forex) tetap **buang**.
13. **"Hoax" / "gak percaya"** tanpa penilaian atas aturannya = **netral**.
14. **"Masih aman" / "aku masih bisa main"** tanpa penilaian (cuek) = **netral**. Jika jelas menyindir bahwa aturan tidak berguna ("percuma, umur 10 masih bisa 😂 omon-omon") = **negatif**.

## Contoh

| Komentar | Label |
|---|---|
| Setuju banget, anak sekarang kecanduan HP | positif |
| Akhirnya pemerintah bertindak, harusnya dari dulu | positif |
| Gak setuju, anak juga butuh info dan hiburan | negatif |
| Percuma, nanti pakai akun orang tuanya | negatif |
| Verifikasi umurnya pakai KTP? data bocor lagi dong | negatif |
| Wah hebat, masalah bangsa selesai dengan blokir TikTok 😂 | negatif |
| Ini berlaku buat YouTube Kids juga gak? | netral |
| Aturannya mulai 28 Maret 2026 ya, bertahap | netral |
| First! | buang |
| Presenternya cantik | buang |

## Prosedur
1. Pilot 50 komentar → baca ulang pedoman → perbaiki jika perlu (catat perubahannya).
2. Label satu per satu, jangan melihat label orang lain.
3. Kolom `catatan` untuk kasus ragu atau sarkasme.
4. Claude melabeli subset 600 komentar secara buta dengan pedoman ini. Kappa dihitung, lalu ketidaksepakatan ditinjau Aditya. **Label final = label Aditya.**
5. Baris `mode`=BUTA (600) dikerjakan dulu, tanpa membuka/melihat kolom `saran_claude` (sembunyikan kolom itu saat mengerjakan).
6. Baris `mode`=saran (2.400): baca komentar, bandingkan dengan `saran_claude`. Setuju → biarkan `label` kosong. Tidak setuju → isi `label` dengan label yang benar. Jumlah koreksi dilaporkan (`verifikasi_saran.json`).
7. **Adjudikasi (27 Nov 2026).** Setelah kappa dihitung, label BUTA yang menyimpang dari aturan 10 dan 12 diperbaiki (catatan "adjudikasi"). Label buta asli disimpan di kolom `label_awal` dan hanya kolom itu yang dipakai untuk kappa.
