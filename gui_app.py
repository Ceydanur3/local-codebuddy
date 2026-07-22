import os
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
from embedding_store import LocalVectorStore

# --- Sayfa Ayarları ---
st.set_page_config(
    page_title="Local CodeBuddy - RAG Workspace",
    page_icon="🤖",
    layout="wide"
)

# --- Vektör Veritabanı ---
@st.cache_resource
def init_vector_db():
    return LocalVectorStore()

db = init_vector_db()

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

# --- Sol Menü (Sidebar) ---
with st.sidebar:
    st.title("📂 Doküman Merkezi")
    st.write("PDF veya TXT formatındaki ders notlarınızı yükleyin.")
    
    uploaded_files = st.file_uploader(
        "Dosya Seçin",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    
    if st.button("🚀 Dokümanları Yükle & İndeksle", type="primary"):
        if uploaded_files:
            data_dir = "./data"
            if not os.path.exists(data_dir):
                os.makedirs(data_dir)
            
            toplam_parca = 0
            with st.spinner("Dokümanlar işleniyor..."):
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(data_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    if uploaded_file.name.endswith(".txt"):
                        content = uploaded_file.read().decode("utf-8")
                        parcalar = metni_parcala(content)
                        for p in parcalar:
                            db.add_document(p)
                        toplam_parca += len(parcalar)
                        
                    elif uploaded_file.name.endswith(".pdf"):
                        reader = PdfReader(file_path)
                        pdf_metni = ""
                        for page in reader.pages:
                            pdf_metni += page.extract_text() or ""
                        parcalar = metni_parcala(pdf_metni)
                        for p in parcalar:
                            db.add_document(p)
                        toplam_parca += len(parcalar)
            
            st.success(f"✅ {toplam_parca} bilgi parçası hafızaya eklendi!")
        else:
            st.warning("Lütfen önce bir dosya seçin.")

    st.divider()
    st.subheader("⚙️ Sistem Bilgisi")
    st.info("**Model:** `phi-3.5-mini`  \n**Engine:** Foundry Local  \n**Mod:** %100 Çevrimdışı")

# --- Ana Ekran Başlık ---
st.title("🤖 Local CodeBuddy RAG")
st.caption("Azure Foundry Local • Çevrimdışı Yapay Zeka Çalışma Alanı")
st.divider()

# --- Chat Geçmişi ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Foundry Local Bağlantısı ---
client = OpenAI(
    base_url="http://127.0.0.1:65172/v1",
    api_key="foundry-local-offline"
)

# --- Chat Giriş Alanı ---
if soru := st.chat_input("Yüklediğiniz dökümanlar hakkında soru sorun..."):
    # 1. Kullanıcı Mesajı
    st.chat_message("user").markdown(soru)
    st.session_state.messages.append({"role": "user", "content": soru})
    
    # 2. Vektör Araması
    arama_sonuclari = db.search(soru, top_k=2)
    if arama_sonuclari and arama_sonuclari[0]['score'] > 0.3:
        baglam = "\n".join([f"• {res['text']}" for res in arama_sonuclari])
        kaynak_metni = f"\n\n---\n> 📌 **Kaynak Referanslar:**\n> {baglam}"
    else:
        baglam = "İlgili dökümanlarda doğrudan bilgi bulunamadı."
        kaynak_metni = ""

    # 3. Prompt
    system_prompt = (
        "Sen yerel dökümanlarla çalışan akıllı bir asistansın. "
        "Soruları dökümana dayanarak net, açık ve anlaşılır şekilde Türkçe cevapla."
    )
    
    api_messages = [{"role": "system", "content": system_prompt}]
    for msg in st.session_state.messages[-4:]:
        api_messages.append({"role": msg["role"], "content": msg["content"]})
    
    api_messages[-1]["content"] = f"Kaynak Dökümanlar:\n{baglam}\n\nSoru: {soru}"

    # 4. Yanıt Oluşturma
    with st.chat_message("assistant"):
        with st.spinner("Model yanıt üretiyor..."):
            try:
                response = client.chat.completions.create(
                    model="phi-3.5-mini",
                    messages=api_messages,
                    temperature=0.2
                )
                cevap_metni = response.choices[0].message.content
                tam_gosterim = cevap_metni + kaynak_metni
                st.markdown(tam_gosterim)
                st.session_state.messages.append({"role": "assistant", "content": tam_gosterim})
            except Exception as e:
                st.error(f"❌ **Bağlantı Hatası:** Foundry Local sunucusuna ulaşılamadı. Portu kontrol edin. Detay: {e}")