# required libraries

import pytchat
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline

# =========================================================
# CONFIGURATION
# =========================================================

# VIDEO's ID 
# Example:
# https://www.youtube.com/watch?v=vhLKBnG2fkk
#
# use only:
# vhLKBnG2fkk

VIDEO_ID = "_6cfUXA1UUw"

TEMPO_INICIAL = "07:36:38"
TEMPO_FINAL = "09:33:00"

# Output settings

ARQUIVO_SAIDA = "chat_classificado.csv"


# LOADING AI MODEL

print("Loading AI model...")

classifier = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

print("Model loaded!")


# TEAM KEYWORDS

TIMES = {


    "Brasil": [
        "Brasil",
        "brasil",
        "Brasa",
        "Brasileira",
        "brasileira",
        "seleção",
        "Hexa"    
    ]
}

# FUNCTIONS

def tempo_para_segundos(t):

    partes = list(map(int, t.split(":")))

    # MM:SS
    if len(partes) == 2:

        minutos, segundos = partes

        return minutos * 60 + segundos

    # HH:MM:SS
    elif len(partes) == 3:

        horas, minutos, segundos = partes

        return horas * 3600 + minutos * 60 + segundos

    return 0

def tempo_para_minuto(t):

    partes = list(map(int, t.split(":")))

    if len(partes) == 2:

        minutos, segundos = partes

        return minutos

    elif len(partes) == 3:

        horas, minutos, segundos = partes

        return horas * 60 + minutos

    return 0


def detectar_time(texto):

    texto = texto.lower()

    encontrados = []

    for time, palavras in TIMES.items():

        for palavra in palavras:

            if palavra in texto:

                encontrados.append(time)

                break

    if len(encontrados) == 0:
        return "Nenhum"

    if len(encontrados) == 1:
        return encontrados[0]

    return "Múltiplos"


def detectar_sentimento(texto):

    try:

        resultado = classifier(texto)[0]

        label = resultado["label"]
        score = resultado["score"]

        # Convert label to offensive (True/False)
        ofensivo = label.lower() == "negative"

        return label, ofensivo, score

    except Exception as e:

        print("AI Error:", e)

        return "unknown", False, 0.0


# =========================================================
# TIME CONVERSION
# =========================================================

inicio = tempo_para_segundos(TEMPO_INICIAL)

fim = tempo_para_segundos(TEMPO_FINAL)

# =========================================================
# CONNECT TO CHAT
# =========================================================

print("Connecting to live chat...")

chat = pytchat.create(video_id=VIDEO_ID)

dados = []

contador = 0

# =========================================================
# MAIN LOOP
# =========================================================

while chat.is_alive():

    for c in chat.get().sync_items():

        try:

            # =============================================
            # TIMING
            # =============================================

            tempo_atual = tempo_para_segundos(
                c.elapsedTime
            )

            # Skip messages before the specified start time
            if tempo_atual < inicio:
                continue

            # Stop after the specified end time
            if tempo_atual > fim:

                print("\nEnd of time interval!")

                chat.terminate()

                break

            # =============================================
            # MESSAGE DATA
            # =============================================

            mensagem = c.message

            autor = c.author.name

            # =============================================
            # DETECT TEAM
            # =============================================

            time_detectado = detectar_time(
                mensagem
            )

            # =============================================
            # DETECT SENTIMENT
            # =============================================

            sentimento, ofensivo, score = detectar_sentimento(
                mensagem
            )

            # =============================================
            # TERMINAL DISPLAY
            # =============================================

            print("=" * 60)

            print("Time:", c.elapsedTime)

            print("Author:", autor)

            print("Message:", mensagem)

            print("Team:", time_detectado)

            print("Sentiment:", sentimento)

            print("Offensive:", ofensivo)

            print("Score:", round(score, 3))

            # =============================================
            # SAVE DATA
            # =============================================

            dados.append({

                "tempo": c.elapsedTime,

                "autor": autor,

                "mensagem": mensagem,

                "time": time_detectado,

                "sentimento": sentimento,

                "ofensivo": ofensivo,

                "score": score
            })

            contador += 1

        except Exception as e:

            print("Error:", e)

# =========================================================
# EXPORT TO CSV & PLOT
# =========================================================

print("\nSaving CSV...")

df = pd.DataFrame(dados)

df["minuto"] = df["tempo"].apply(tempo_para_minuto)

ofensivas = df[df["ofensivo"] == True]

ofensivas_por_minuto = (
    ofensivas
    .groupby("minuto")
    .size()
    .reset_index(name="quantidade")
)

plt.figure(figsize=(14, 6))

plt.plot(
    ofensivas_por_minuto["minuto"],
    ofensivas_por_minuto["quantidade"],
    marker="o"
)

plt.title("Offensive Messages per Minute")
plt.xlabel("Minute")
plt.ylabel("Count")
plt.grid(True)

plt.savefig("mensagens_ofensivas_por_minuto.png")

df.to_csv(
    ARQUIVO_SAIDA,
    index=False,
    encoding="utf-8-sig"
)

# =========================================================
# STATISTICS
# =========================================================

print("\n")

print("=" * 60)

print("FINISHED")

print("=" * 60)

print("Analyzed messages:", contador)

print("\nMessages per team:\n")

print(df["time"].value_counts())

print("\nOffensive messages:\n")

print(df["ofensivo"].value_counts())

print("\nSaved file:")

print(ARQUIVO_SAIDA)