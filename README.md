# Gezgin Satıcı Probleminin (`kroA100`) Hibrit Karınca Kolonisi Optimizasyonu (`ACO + 2-opt`) ile Çözümü

Bu depo, Metasezgisel Optimizasyon dersi kapsamında standart **TSPLIB `kroA100`** (100 şehirli simetrik Öklid TSP) veri seti üzerinde geliştirilen **Hibrit Karınca Kolonisi Optimizasyonu (`ACO + 2-opt`)** algoritmasının kaynak kodlarını, deney verilerini ve görselleştirmelerini içermektedir.

## Proje Yapısı

```text
aco-2opt-tsp-kroa100/
├── data/
│   └── kroA100.tsp                  # TSPLIB 100 şehir koordinat veri seti (Optimum: 21.282)
├── grafikler/
│   ├── 01_kroa100_en_iyi_tur.png    # Bulunan en iyi rotanın haritası (21.346, %0,30 sapma)
│   ├── 02_kroa100_yakinsama.png     # 10 bağımsız koşunun yakınsama eğrileri
│   ├── 03_buharlasma_kutu_grafigi.png # Buharlaşma oranı (ρ) duyarlılık analizi
│   ├── 04_yontem_karsilastirma.png  # Eşit süre bütçesinde 5 yöntem karşılaştırması
│   ├── ek1_kroa100_sehir_konumlari.png
│   ├── ek2_rastgele_vs_nn_vs_aco.png
│   ├── ek3_ortak_kenar_analizi.png
│   ├── ek4_aco_2opt_akis_semasi.png
│   ├── ek5_iterasyon_analizi.png
│   └── ek6_karinca_feromon_yollari.png
├── aco_algoritmasi.py               # Ana algoritma ve canlı demo betiği (~9.7 sn)
├── rapor_ek_gorseller.py            # Tüm 300 DPI analiz grafiklerini üreten betik
└── README.md
