import cv2
from ultralytics import YOLO
from deep_translator import GoogleTranslator

# Türkçe karakterleri tamamen standart İngilizce karakterlere çeviren fonksiyon
def karakter_temizle(metin):
    kaynak = "şçğüöıŞÇĞÜÖİ"
    hedef  = "scguoiSCGUOI"
    tablo = str.maketrans(kaynak, hedef)
    return metin.translate(tablo).upper()

# 1. Hazır YOLO yapay zeka modelini yükle
model = YOLO("yolov8n.pt")

# 2. Otomatik Çeviriciyi Başlat
cevirici = GoogleTranslator(source='en', target='tr')
cevrilmis_kelimeler = {}

# 3. Bilgisayarın kamerasını başlat
cap = cv2.VideoCapture(0)

print("--- YAPAY ZEKA SAYAÇ BAŞLADI ---")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera görüntüsü alınamadı!")
        break

    # --- 🔄 GERÇEK YÖNÜ AYARLAMA (AYNA EFEKTİNİ DÜZELTME) ---
    # Bu komut sayesinde sol elini kaldırdığında ekranda da sol elin kalkacak.
    frame = cv2.flip(frame, 1)

    results = model(frame, verbose=False)
    nesne_sayaclari = {}

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            guven_orani = round(float(box.conf[0]), 2)
            cls = int(box.cls[0])
            ingilizce_ad = model.names[cls]

            if ingilizce_ad not in cevrilmis_kelimeler:
                try:
                    turkce_cevirisi = cevirici.translate(ingilizce_ad)
                    temiz_ad = karakter_temizle(turkce_cevirisi)
                    cevrilmis_kelimeler[ingilizce_ad] = temiz_ad
                except:
                    cevrilmis_kelimeler[ingilizce_ad] = ingilizce_ad.upper()
            
            nesne_adi = cevrilmis_kelimeler[ingilizce_ad]

            if guven_orani > 0.40:
                nesne_sayaclari[nesne_adi] = nesne_sayaclari.get(nesne_adi, 0) + 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                etiket = f"{nesne_adi} %{int(guven_orani * 100)}"
                cv2.putText(frame, etiket, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Sol üst köşeye anlık sayım sonuçlarını temiz yazdır
    y_offset = 30
    for isim, adet in nesne_sayaclari.items():
        tabela = f"{isim}: {adet}"
        cv2.putText(frame, tabela, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        y_offset += 25

    cv2.imshow("YOLO Otomatik Turkce Nesne Sayici", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()