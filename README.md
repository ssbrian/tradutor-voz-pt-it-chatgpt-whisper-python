# Tradutor de Voz Português-Italiano (PT-IT / IT-PT)

Projeto **"Conversando por Voz Com o ChatGPT Utilizando Whisper (OpenAI) e Python"** do **Bootcamp Banco Bradesco - GenAI & Dados**. A proposta do projeto é replicar o código-fonte original fornecido (https://bit.ly/41XfKaM).

Minha adaptação individual é criar um tradutor de voz **Português-Italiano (PT-IT / IT-PT)** a partir do código-fonte original.

## Sumário

- [1 - Adaptação para funcionamento através de uma API Gratuita do Groq](#1---adaptação-para-funcionamento-através-de-uma-api-gratuita-do-groq)
- [2 - Alteração do código para criar um tradutor de voz Português-Italiano (PT-IT / IT-PT)](#2---alteração-do-código-para-criar-um-tradutor-de-voz-português-italiano-pt-it--it-pt)
  - [A) Detecção automática de idioma com Whisper](#a-whisper-detecta-automaticamente-se-você-falou-em-pt-ou-it-sem-travar-languagept)
  - [B) Tradução bidirecional com Groq](#b-groq-decide-a-saída-oposta-pt--it-ou-it--pt-e-traduz-apenas-o-texto)
  - [C) Síntese de voz com gTTS](#c-gtts-fala-a-tradução-no-idioma-de-saída-target_lang)
- [3 - Testes de entrada e saída](#3---testes-de-entrada-e-saída)
  - [A) Português-Italiano](#a-português-italiano)
  - [B) Italiano-Português](#b-italiano-português)
- [4 - Criação de interface para um usuário em HTML](#4---criação-de-interface-para-um-usuário-em-html)
- [Notebook no Google Colab](#notebook-no-google-colab)

---

## 1 - Adaptação para funcionamento através de uma API Gratuita do Groq

* Alteração do 7ª Célula

Alteração da API OpenAI por uma gratuita da Groq, além de proteger a chave em Modo Segredo do Google Colab:

```python
import os
from openai import OpenAI

# Inicializa o cliente usando o endpoint da Groq
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get('GROQ_API_KEY')
)

# Envia a transcrição para um modelo suportado pela Groq
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": transcription}
    ]
)

# Obtém e exibe a resposta
chatgpt_response = response.choices[0].message.content
print(chatgpt_response)
```

## 2 - Alteração do código para criar um tradutor de voz Português-Italiano (PT-IT / IT-PT)

Para isso serão feitas as alterações:

### A) Whisper detecta automaticamente se você falou em pt ou it (sem travar language='pt'):

* Alteração do 4ª Célula

```python
import whisper

model = whisper.load_model("small")
result = model.transcribe(record_file, fp16=False)

detected_lang = result["language"] if result.get("language") in ("pt", "it") else "pt"
transcription = result["text"].strip()

print(f"Idioma de entrada detectado: {detected_lang}")
print(f"Transcrição: {transcription}")
```

### B) Groq decide a saída oposta (pt → it ou it → pt) e traduz apenas o texto:

* Alteração novamente do 7ª Célula

```python
import os
from openai import OpenAI

target_lang = "it" if detected_lang == "pt" else "pt"
lang_names = {"pt": "português", "it": "italiano"}

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY"),
)

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "system",
            "content": (
                f"Você é um tradutor bidirecional português-italiano. "
                f"Traduza o texto de {lang_names[detected_lang]} para {lang_names[target_lang]}. "
                f"Retorne APENAS a tradução, sem explicações, sem aspas e sem Markdown."
            ),
        },
        {"role": "user", "content": transcription},
    ],
)

chatgpt_response = response.choices[0].message.content.strip()
print(f"Entrada: {detected_lang} -> Saída: {target_lang}")
print(chatgpt_response)
```

### C) gTTS fala a tradução no idioma de saída (target_lang):

* Alteração da 9ª Célula

```python
from gtts import gTTS
from IPython.display import Audio, display

gtts_object = gTTS(text=chatgpt_response, lang=target_lang, slow=False)
response_audio = "/content/response_audio.wav"
gtts_object.save(response_audio)
display(Audio(response_audio, autoplay=True))
```

## 3 - Testes de entrada e saída

### A) Português-Italiano

- Áudio gravação: [01-request_audio(PT-IT).wav](./01-request_audio(PT-IT).wav)
- Imagem identificação de entrada:
  ![01-identificacao_entrada_pt.png](./01-identificacao_entrada_pt.png)
- Imagem tradução de saída:
  ![01-traducao_saida_it.png](./01-traducao_saida_it.png)
- Áudio saída: [01-response_audio(PT-IT).wav](./01-response_audio(PT-IT).wav)

### B) Italiano-Português

- Áudio gravação: [02-request_audio(IT-PT).wav](./02-request_audio(IT-PT).wav)
- Imagem identificação de entrada:
  ![02-identificacao_entrada_it.png](./02-identificacao_entrada_it.png)
- Imagem tradução de saída:
  ![02-traducao_saida_pt.png](./02-traducao_saida_pt.png)
- Áudio saída: [02-response_audio(IT-PT).wav](./02-response_audio(IT-PT).wav)

## 4 - Criação de interface para um usuário em HTML

Ao fim, uma interface HTML onde grava-se áudio por tempo definido pelo usuário:

![interfaceHTML.png](./interfaceHTML.png)

## Notebook no Google Colab

Por fim, pode acessar o link do notebook: https://colab.research.google.com/drive/1zijhFA2J0YIilN1XO2Z3jmhEmnIAzmVC?usp=sharing
