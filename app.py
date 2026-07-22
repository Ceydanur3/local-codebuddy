import os
from openai import OpenAI
from pypdf import PdfReader
from embedding_store import LocalVectorStore

# 1. Tamamen Çevrimdışı Vektör Deposu
db = LocalVectorStore()

# Metinleri anlamsal bloklara (Chunk) bölen yardımcı fonksiyon
def metni_parcala(metin, parca_boyutu=300, cakisma=50):
    parcalar = []
    baslangic = 0
    while baslangic < len(metin):
        bitis = baslangic + parca_boyutu
        parca = metin[baslangic:bitis].strip()
        if parca:
            parcalar.append(parca)
        baslangic += parca_boyutu - cakisma
    return parcalar

# Data klasörünü tara ve hem TXT hem PDF dosyalarını oku
DATA_DIR = "./data"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

print("--- Lokal Belgeler Okunuyor (.txt ve .pdf) ---")
okunan_dosya_sayisi = 0

for filename in os.listdir(DATA_DIR):
    file_path = os.path.join(DATA_DIR, filename)
    
    # 1. Düz Metin (.txt) Dosyalarını Okuma
    if filename.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            icerik = f.read()
            parcalar = metni_parcala(icerik)
            for p in parcalar:
                db.add_document(p)
        okunan_dosya_sayisi += 1
        print(f" Yüklendi: {filename}")
        
    # 2. PDF (.pdf) Dosyalarını Okuma
    elif filename.endswith(".pdf"):
        reader = PdfReader(file_path)
        pdf_metni = ""
        for page in reader.pages:
            pdf_metni += page.extract_text() or ""
        
        parcalar = metni_parcala(pdf_metni)
        for p in parcalar:
            db.add_document(p)
        okunan_dosya_sayisi += 1
        print(f" Yüklendi (PDF): {filename}")

print(f"\nToplam {okunan_dosya_sayisi} dosya başarıyla endekslendi!\n")

# 2. Foundry Local Bağlantısı
client = OpenAI(
    base_url="http://127.0.0.1:65172/v1",  # PowerShell'deki aktif portun
    api_key="foundry-local-offline"
)

# Sohbet Geçmişi (Memory) Deposu
sohbet_gecmisi = []

def local_rag_chat(soru):
    # Bilgi Havuzundan Yerel Arama
    arama_sonuclari = db.search(soru, top_k=2)
    
    if arama_sonuclari and arama_sonuclari[0]['score'] > 0.3:
        baglam = "\n".join([res['text'] for res in arama_sonuclari])
    else:
        baglam = "İlgili dökümanlarda doğrudan bilgi bulunamadı."

    system_prompt = (
        "Sen internet bağlantısı olmayan, tamamen yerel dökümanlarla çalışan akıllı bir asistansın. "
        "Sana sağlanan kaynak dökümanlara ve önceki konuşma geçmişine dayanarak kısa ve öz cevap ver."
    )
    
    # Model için mesaj listesini oluşturuyoruz (Hafıza dahil)
    messages = [{"role": "system", "content": system_prompt}]
    
    # Önceki sohbet geçmişini ekle (Hafıza)
    for g in sohbet_gecmisi[-4:]: # Son 2 soru-cevabı hatırlar
        messages.append(g)
        
    # Yeni soruyu ve çekilen dökümanı ekle
    user_content = f"Kaynak Dökümanlar:\n{baglam}\n\nSoru: {soru}"
    messages.append({"role": "user", "content": user_content})

    try:
        response = client.chat.completions.create(
            model="phi-3.5-mini",
            messages=messages,
            temperature=0.2
        )
        cevap = response.choices[0].message.content
        
        # Geçmişe kaydet (Hafıza)
        sohbet_gecmisi.append({"role": "user", "content": soru})
        sohbet_gecmisi.append({"role": "assistant", "content": cevap})
        
        return cevap
    except Exception as e:
        return f"Foundry Local bağlantı hatası! Sunucunun açık olduğundan emin olun. Detay: {e}"

# 3. İnteraktif Chat
if __name__ == "__main__":
    print("='local-codebuddy' v2.0= (PDF + Chunking + Hafıza Destekli)")
    print("Çıkmak için 'exit' yazabilirsiniz.\n")
    
    while True:
        kullanici_sorusu = input("Sorunuz: ")
        if kullanici_sorusu.lower() == 'exit':
            print("Çevrimdışı asistan kapatılıyor...")
            break
        
        if not kullanici_sorusu.strip():
            continue
            
        cevap = local_rag_chat(kullanici_sorusu)
        print(f"\nCevap: {cevap}\n" + "-"*40)