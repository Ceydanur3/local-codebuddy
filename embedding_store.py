import os
from sentence_transformers import SentenceTransformer
import sklearn.metrics.pairwise

# 1. Metinleri Vektöre Çevirecek Küçük ve Hızlı Bir Model Yüklüyoruz
# Tamamen lokal çalışır, internete ihtiyaç duymaz.
print("Lokal embedding modeli yükleniyor, lütfen bekleyin...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

class LocalVectorStore:
    def __init__(self):
        self.documents = []
        self.embeddings = []

    def add_document(self, text):
        """Metni listeye ekler ve vektörünü (embedding) hesaplar."""
        self.documents.append(text)
        # Metni 384 boyutlu bir sayı dizisine çeviriyoruz
        vector = embedding_model.encode(text)
        self.embeddings.append(vector)

    def search(self, query, top_k=2):
        """Soru ile dökümanlar arasındaki benzerliği ölçer ve en yakın olanları döner."""
        if not self.documents:
            return []
        
        # Sorunun vektörünü hesapla
        query_vector = embedding_model.encode(query).reshape(1, -1)
        
        # Kosinüs benzerliği kullanarak en yakın dökümanları bul
        similarities = sklearn.metrics.pairwise.cosine_similarity(query_vector, self.embeddings)[0]
        
        # En yüksek skora sahip olanları sırala
        top_indices = similarities.argsort()[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "text": self.documents[idx],
                "score": similarities[idx]
            })
        return results

# Test etmek için örnek bir veri tabanı oluşturalım
if __name__ == "__main__":
    db = LocalVectorStore()
    
    # Yapay zekaya öğreteceğimiz lokal bilgiler
    db.add_document("Fırat Üniversitesi Yazılım Mühendisliği bölümü Elazığ'dadır.")
    db.add_document("Ohm Kanunu formülü V = I * R şeklindedir. Voltaj, akım ve direnç arasındaki ilişkiyi açıklar.")
    db.add_document("React, kullanıcı arayüzleri oluşturmak için kullanılan popüler bir JavaScript kütüphanesidir.")
    
    print("\nVektör veritabanı başarıyla oluşturuldu!")
    
    # Küçük bir test araması yapalım
    soru = "Elektrik devrelerindeki V=IR formülü nedir?"
    en_yakin = db.search(soru, top_k=1)
    
    print(f"\nSoru: {soru}")
    print(f"Bulunan En Alakalı Döküman: {en_yakin[0]['text']} (Benzerlik Skoru: {en_yakin[0]['score']:.2f})")