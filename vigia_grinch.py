import cv2
import vlc
import ctypes
import threading
import numpy as np
import time
import json
import base64
import random
import asyncio
import websockets
import urllib.request
import urllib.error
import os
import sys
import argparse
import socket
import http.server
import socketserver
import webbrowser
from datetime import datetime
from ultralytics import YOLO

# ==============================================================================
# CARREGAMENTO DE VARIÁVEIS DE AMBIENTE (.env) E CONFIGURAÇÃO DA API
# ==============================================================================
def _carregar_env_local():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha or linha.startswith("#") or "=" not in linha:
                continue
            chave, valor = linha.split("=", 1)
            chave = chave.strip()
            valor = valor.strip().strip('"').strip("'")
            if chave and chave not in os.environ:
                os.environ[chave] = valor

_carregar_env_local()

SUA_CHAVE_GEMINI_AQUI = ""
GEMINI_API_KEY = SUA_CHAVE_GEMINI_AQUI.strip() or os.environ.get("GEMINI_API_KEY", "").strip()

DEFAULT_RTSP_URL = os.environ.get("RTSP_URL", "").strip()

def log_terminal(categoria, mensagem):
    hora = datetime.now().strftime("%H:%M:%S")
    print(f"[{hora}] [{categoria}] {mensagem}", flush=True)

try:
    import edge_tts
    TEM_EDGE_TTS = True
    log_terminal("SISTEMA", "Motor de voz neural 'edge-tts' (PT-BR) carregado com sucesso!")
except ImportError:
    TEM_EDGE_TTS = False
    log_terminal("AVISO", "Pacote 'edge-tts' não encontrado. Rode: pip install edge-tts")

# ==============================================================================
# SERVIDOR WEB EMBUTIDO (Disponibiliza o index.html e o 3D sem erro de CORS)
# ==============================================================================
def iniciar_servidor_web(porta=8000):
    diretorio = os.path.dirname(os.path.abspath(__file__))
    class QuietHTTPHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=diretorio, **kwargs)
        def log_message(self, format, *args):
            pass # Silencia logs de requisição para manter o terminal limpo

    try:
        socketserver.TCPServer.allow_reuse_address = True
        with socketserver.TCPServer(("", porta), QuietHTTPHandler) as httpd:
            log_terminal("WEB 3D", f"Interface 3D do Grinch rodando em: http://localhost:{porta}")
            try:
                webbrowser.open(f"http://localhost:{porta}")
            except Exception:
                pass
            httpd.serve_forever()
    except Exception as e:
        log_terminal("WEB 3D", f"Aviso no servidor web (porta {porta}): {e}")

# ==============================================================================
# DESCOBRIDOR AUTOMÁTICO DE MODELOS GEMINI HABILITADOS
# ==============================================================================
MODELOS_CANDIDATOS = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash-lite-preview-06-17",
    "gemini-3-flash-preview",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-pro",
    "gemini-pro-latest"
]
MODELO_GEMINI_VALIDADO = None

def atualizar_lista_modelos_da_conta():
    global MODELOS_CANDIDATOS
    if not GEMINI_API_KEY:
        return
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=6) as resp:
            dados = json.loads(resp.read().decode("utf-8"))
            modelos_api = []
            for m in dados.get("models", []):
                nome = m.get("name", "").replace("models/", "")
                metodos = m.get("supportedGenerationMethods", [])
                if "generateContent" in metodos and nome != "gemini-2.5-flash":
                    if any(k in nome for k in ["gemini-2.5", "gemini-3", "gemini-2.0", "flash", "pro"]):
                        if not any(bloqueado in nome for bloqueado in ["tts", "image", "embedding", "vision-"]):
                            modelos_api.append(nome)

            if modelos_api:
                modelos_api.sort(key=lambda x: (0 if "flash" in x else 1, 0 if "lite" in x else 1))
                for m in reversed(modelos_api):
                    if m not in MODELOS_CANDIDATOS:
                        MODELOS_CANDIDATOS.insert(0, m)
                log_terminal("CONFIG IA", f"Modelos disponíveis na sua conta: {', '.join(MODELOS_CANDIDATOS[:5])}")
    except Exception as e:
        log_terminal("CONFIG IA", f"Aviso ao listar modelos (usando lista padrão): {e}")

if GEMINI_API_KEY:
    log_terminal("CONFIG IA", f"Chave GEMINI_API_KEY detectada ({GEMINI_API_KEY[:6]}...{GEMINI_API_KEY[-4:]}). Verificando modelos...")
    atualizar_lista_modelos_da_conta()
else:
    log_terminal("CONFIG IA", "Nenhuma GEMINI_API_KEY configurada. Usando GERADOR LOCAL (OFFLINE).")

# ==============================================================================
# CAPTURA DE VÍDEO (VLC PARA RTSP E OPENCV PARA WEBCAM/FALLBACK)
# ==============================================================================
class VLCVideoCapture:
    def __init__(self, rtsp_url, width=640, height=360):
        self.rtsp_url = rtsp_url
        self.width = width
        self.height = height
        self.frame_buf = (ctypes.c_ubyte * (width * height * 4))()
        self.frame_ptr = ctypes.cast(self.frame_buf, ctypes.c_void_p)
        self.latest_frame = None
        self.ret = False
        self.last_frame_time = time.time()
        self.frame_id = 0
        self.lock = threading.Lock()
        self.running = True
        self._iniciar_vlc()

    def _iniciar_vlc(self):
        @vlc.CallbackDecorators.VideoLockCb
        def _lock(opaque, planes):
            planes[0] = self.frame_ptr.value
            return None

        @vlc.CallbackDecorators.VideoUnlockCb
        def _unlock(opaque, picture, planes):
            pass

        @vlc.CallbackDecorators.VideoDisplayCb
        def _display(opaque, picture):
            if not self.running:
                return
            arr = np.ctypeslib.as_array(self.frame_buf).reshape((self.height, self.width, 4))
            with self.lock:
                self.latest_frame = arr[:, :, :3].copy()
                self.ret = True
                self.last_frame_time = time.time()
                self.frame_id += 1

        self._lock_cb = _lock
        self._unlock_cb = _unlock
        self._display_cb = _display

        self.instance = vlc.Instance("--no-audio", "--network-caching=350", "--live-caching=350", "--clock-jitter=0", "--quiet")
        self.player = self.instance.media_player_new()
        self.player.set_media(self.instance.media_new(self.rtsp_url))
        self.player.video_set_format("RV32", self.width, self.height, self.width * 4)
        self.player.video_set_callbacks(self._lock_cb, self._unlock_cb, self._display_cb, None)
        self.player.play()

    def read(self):
        if self.ret and (time.time() - self.last_frame_time > 4.5):
            log_terminal("CÂMERA", "Stream RTSP sem novos frames há 4.5s. Reconectando automaticamente...")
            self.last_frame_time = time.time()
            try:
                self.player.stop()
                self.player.play()
            except Exception:
                pass

        with self.lock:
            if not self.ret or self.latest_frame is None:
                return False, None, 0
            return True, self.latest_frame.copy(), self.frame_id

    def release(self):
        self.running = False
        try:
            self.player.stop()
            self.player.release()
            self.instance.release()
        except Exception:
            pass

class OpenCVVideoCapture:
    def __init__(self, src=0, width=640, height=360):
        self.src = int(src) if str(src).isdigit() else src
        self.width = width
        self.height = height
        self.cap = cv2.VideoCapture(self.src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret = False
        self.latest_frame = None
        self.frame_id = 0
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        frame = cv2.resize(frame, (self.width, self.height))
                    with self.lock:
                        self.latest_frame = frame
                        self.ret = True
                        self.frame_id += 1
                else:
                    time.sleep(0.02)
            else:
                time.sleep(0.1)

    def read(self):
        with self.lock:
            if not self.ret or self.latest_frame is None:
                return False, None, 0
            return True, self.latest_frame.copy(), self.frame_id

    def release(self):
        self.running = False
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass

# ==============================================================================
# DETECTOR YOLOV8 E TRADUÇÃO DE OBJETOS
# ==============================================================================
log_terminal("SISTEMA", "Carregando YOLOv8 Detector de Objetos (yolov8n.pt)...")
model = YOLO("yolov8n.pt")

TRADUCAO_OBJETOS = {
    "person": "humano",
    "dog": "cachorro",
    "cat": "gato",
    "cell phone": "celular",
    "backpack": "mochila",
    "handbag": "bolsa",
    "bottle": "garrafa/copo",
    "cup": "copo",
    "chair": "cadeira",
    "couch": "sofá",
    "bed": "cama",
    "bicycle": "bicicleta",
    "car": "carro",
    "motorcycle": "moto",
    "bus": "ônibus",
    "truck": "caminhão",
    "traffic light": "semáforo",
    "umbrella": "guarda-chuva",
    "tie": "gravata",
    "sports ball": "bola",
    "tv": "TV",
    "laptop": "notebook",
    "refrigerator": "geladeira"
}

ALVOS_VALIDOS = {"humano", "cachorro", "gato", "celular", "mochila", "bolsa", "guarda-chuva", "moto", "carro", "bicicleta", "ônibus", "caminhão"}

def descobrir_cor_roupa(frame_bgr, box_xyxy):
    h_img, w_img, _ = frame_bgr.shape
    x1, y1, x2, y2 = map(int, box_xyxy)
    ty1, ty2 = max(0, y1 + int((y2 - y1) * 0.25)), min(h_img, y1 + int((y2 - y1) * 0.60))
    tx1, tx2 = max(0, x1 + int((x2 - x1) * 0.25)), min(w_img, x2 - int((x2 - x1) * 0.25))

    recorte = frame_bgr[ty1:ty2, tx1:tx2]
    if recorte.size == 0:
        return "misteriosa"

    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    h_med = float(np.median(hsv[:, :, 0]))
    s_med = float(np.median(hsv[:, :, 1]))
    v_med = float(np.median(hsv[:, :, 2]))

    if v_med < 55: return "preta"
    if s_med < 45 and v_med > 175: return "branca"
    if s_med < 50: return "cinza"
    if h_med < 10 or h_med >= 165: return "vermelha"
    elif h_med < 22: return "laranja"
    elif h_med < 35: return "amarela"
    elif h_med < 85: return "verde"
    elif h_med < 132: return "azul"
    elif h_med < 165: return "roxa/rosa"
    return "colorida"

# ==============================================================================
# INTERJEIÇÕES E RISADAS RANDOMIZADAS DO GRINCH
# ==============================================================================
INTERJEICOES_GRINCH = [
    "Humpf!",
    "Argh!",
    "Mwahahaha!",
    "Ora, ora, ora...",
    "Pelos pelos do meu dedão verde!",
    "Ai, meus olhos!",
    "Que horror!",
    "Santa rabanada queimada!",
    "Misericórdia natalina!",
    "Uahahahaha!",
    "Olha só o que o radar pegou...",
    "Mas que audácia!",
    "Francamente...",
    "Gaha!",
    "Ugh!",
    "Socorro, meus neurônios!",
    "Pelas barbas mofadas do Papai Noel!",
    "Alerta de mau gosto!",
    "Cruzes!",
    "Vejam só que espetáculo pavoroso...",
    "Ai minha pressão natalina!",
    "Hehehehe!",
    "Mas o que é isso aqui?!"
]

# ==============================================================================
# GERADOR DE FRASES LOCAL DO GRINCH (PT-BR)
# ==============================================================================
def gerar_frase_grinch_local_ptbr(qtd_pessoas, cor_roupa, objetos_detectados):
    interj = random.choice(INTERJEICOES_GRINCH)

    # 1. ANIMAIS
    if "cachorro" in objetos_detectados:
        return random.choice([
            f"{interj} Meu radar detectou um CACHORRO! Vou dar todos os presentes pra esse doguinho e deixar o humano de roupa {cor_roupa} só com um chinelo velho!",
            f"{interj} Olha só, trouxeram reforço canino! O cachorro já ganhou pacote VIP do Grinch, mas você de roupa {cor_roupa} continua na lista dos suspeitos!",
            "Finalmente alguém simpático nesta rua! Cachorrinho, você está convidado para o meu Natal. Os humanos ficam do lado de fora!",
            "Atenção! Cachorro passando! Esse aí merece mais presentes que todos os humanos que passaram hoje!"
        ])

    if "gato" in objetos_detectados:
        return random.choice([
            f"{interj} Um GATO na área! Finalmente alguém com o mesmo humor rabugento que o meu! Já você de roupa {cor_roupa}... nota zero!",
            "Um gato! Finalmente uma criatura que entende que ignorar os outros é uma arte!",
            "Olha o gato passando! Aposto que ele também derrubaria a árvore de Natal só pra me agradar!"
        ])

    # 2. ITENS PESSOAIS E COMPRAS
    if "mochila" in objetos_detectados or "bolsa" in objetos_detectados:
        return random.choice([
            f"{interj} Humano de roupa {cor_roupa} com mochila suspeita! Aposto dez rabanadas que está cheio de presentes ou compras de Natal! Pode ir passando pra cá!",
            f"Olha a sacola e a mochila! Chegando do shopping, né, criatura de roupa {cor_roupa}?! Se tiver panetone de frutas cristalizadas aí dentro, pode dar meia volta!",
            f"Flagrante do Grinch: contrabando natalino detectado na mochila! Vou inspecionar isso aí agora mesmo!",
            "Mochila pesada detectada! Ou é presente de Natal pra me subornar, ou é boleto vencido. Nos dois casos, eu me divirto!"
        ])

    if "guarda-chuva" in objetos_detectados:
        return random.choice([
            f"Olha só, de guarda-chuva aberto e roupa {cor_roupa}! Nem a chuva apaga a insistência dessa gente em comemorar o Natal!",
            "Guarda-chuva detectado! Se chover canivete, eu ainda torço para a tempestade estragar os pisca-piscas da rua toda!",
            f"Pessoa de roupa {cor_roupa} se protegendo da chuva! Cuidado que meu mau humor é 100% à prova d'água!"
        ])

    if "celular" in objetos_detectados:
        return random.choice([
            f"Ei, você de roupa {cor_roupa} grudado nesse CELULAR! Tá pedindo presente por aplicativo ou tirando foto do Grinch?! Guarda isso senão seu presente vira carvão!",
            f"Flagrante do Grinch: humano de roupa {cor_roupa} não larga o celular! Se estiver mandando figurinha de Feliz Natal no grupo da família, eu confisco a sua rabanada!",
            "Mais um humano olhando para uma tela! A humanidade inventou o celular e esqueceu de olhar por onde anda!",
            "Ei! O Papai Noel está online e você ainda não bloqueou ele? Falha grave na segurança natalina!"
        ])

    if "geladeira" in objetos_detectados:
        return random.choice([
            f"{interj} Te peguei no pulo, criatura de roupa {cor_roupa}! Rondando a GELADEIRA antes da hora da ceia, né?! Deixa o pavê e o pernil em paz!",
            f"Alerta no Polo Norte! Humano de roupa {cor_roupa} flagrado perto da geladeira! Meu scanner diz que você veio assaltar a sobremesa escondido!"
        ])

    if "cadeira" in objetos_detectados and ("garrafa/copo" in objetos_detectados or "copo" in objetos_detectados):
        return random.choice([
            f"{interj} Olha a folga da figura de roupa {cor_roupa}: sentadinha na cadeira e com bebida do lado! Quer que o Grinch te abane também ou vai levantar pra ajudar na ceia?!",
            f"{interj} Pessoa de roupa {cor_roupa} esparramada na cadeira com garrafa por perto! Levanta daí senão o trenó passa direto!"
        ])

    if "cadeira" in objetos_detectados or "cama" in objetos_detectados or "sofá" in objetos_detectados:
        return random.choice([
            f"Ora, ora! Muito bonito, né, criatura de roupa {cor_roupa}?! Eu aqui em pé vigiando essa garagem e você aí no maior sossego descansando!",
            "Descansando enquanto eu trabalho? Vou registrar uma reclamação no sindicato dos Grinches!",
            "Que vida boa! Sentado, tranquilo e sem nenhuma preocupação. Claramente um inimigo do meu mau humor!"
        ])

    if "garrafa/copo" in objetos_detectados or "copo" in objetos_detectados:
        return random.choice([
            f"{interj} Meu scanner pegou alguém de roupa {cor_roupa} com bebida por perto! Se não trouxer um copo bem gelado pro Grinch, eu confisco os presentes!",
            "Bebida detectada! E eu aqui trabalhando de graça para proteger a rua do espírito natalino!",
            "Ei! Esse copo parece interessante. Não que eu queira compartilhar um momento de amizade. É só uma fiscalização!"
        ])

    # 3. MOTOS / ENTREGADORES
    if "moto" in objetos_detectados or "motocicleta" in objetos_detectados:
        return random.choice([
            "Olha o motoboy na área! Tomara que seja a pizza ou o pernil que eu mandei entregar na minha caverna!",
            "Moto na pista! Se for entrega do Mercado Livre com compras de Natal, pode descarregar tudo na minha conta!",
            "Vrum, vrum! Calma, piloto! O Papai Noel não vai fugir. Eu já confisquei o trenó dele!",
            "Atenção, duas rodas na área! Se estiver carregando presentes, encoste imediatamente para a fiscalização natalina do Grinch!",
            "Olha a motoca passando! Essa rua virou autódromo e ninguém avisou o Grinch!",
            "Essa moto está tão rápida que vai chegar no Réveillon antes da ceia de Natal!"
        ])

    # 4. CARROS
    if "carro" in objetos_detectados or "automóvel" in objetos_detectados or "automovel" in objetos_detectados:
        return random.choice([
            "Mais um carro passando! A rua está movimentada e eu aqui sem receber adicional de insalubridade natalina!",
            "Carro detectado! Espero que o porta-malas esteja cheio de presentes. Pode deixar tudo aqui!",
            "Olha o trânsito! Eu roubei o Natal, mas não fui eu que inventei o engarrafamento. Dessa vez!",
            "Outro carro! Se cada motorista me desse um presente, eu já teria aposentado meu mau humor!",
            "Atenção, motorista! Você está sendo observado por uma criatura verde sem carteira de Papai Noel!",
            "Carro passando! Aposto que tem alguém aí dentro reclamando do trânsito. Finalmente um humano sensato!",
            "Olha o possante! Se tiver rabanada no banco de trás, considere isso uma abordagem gastronômica!",
            "Fiscalização do Grinch: veículo avistado. Espírito natalino no porta-malas? Vou fingir que não vi!"
        ])

    # 5. ÔNIBUS
    if "ônibus" in objetos_detectados or "onibus" in objetos_detectados:
        return random.choice([
            "Olha o busão! Cabe uma multidão aí dentro e ainda assim não tem lugar para o meu mau humor!",
            "Ônibus passando! Todo mundo indo trabalhar. Que falta de consideração com quem queria ficar dormindo!",
            "Transporte coletivo detectado! Se o Papai Noel estiver aí, avisa que eu quero conversar sobre demissão!",
            "Lá vem o ônibus! Espero que ninguém esteja cantando música de Natal lá dentro. Isso seria uma emergência!",
            "Mais um busão! Essa rua está mais movimentada que shopping na véspera de Natal!"
        ])

    # 6. CAMINHÕES
    if "caminhão" in objetos_detectados or "caminhao" in objetos_detectados:
        return random.choice([
            "Caminhão passando! Se estiver carregado de brinquedos, pode descarregar aqui. Eu faço a distribuição!",
            "Olha o caminhão! Finalmente um veículo que pode carregar todos os presentes que pretendo roubar!",
            "Carga pesada detectada! Espero que seja de panetone. Estou organizando uma operação especial!",
            "Um caminhão na rua! Grande, barulhento e provavelmente mais produtivo que eu nesta madrugada!"
        ])

    # 7. BICICLETAS
    if "bicicleta" in objetos_detectados or "bike" in objetos_detectados:
        return random.choice([
            "Olha o ciclista! Economizando combustível para comprar presentes que eu vou roubar!",
            "Pedalando feliz pela rua? Que absurdo! Cadê o estresse que eu tanto valorizo?",
            "Bicicleta detectada! Pelo menos alguém está fazendo exercício enquanto eu exercito meu mau humor!",
            "Lá vai o ciclista! Se trouxer uma rabanada na cestinha, podemos negociar uma trégua!"
        ])

    # 8. PESSOAS EM GRUPO
    if qtd_pessoas >= 5:
        return random.choice([
            f"ALERTA! Vejo {qtd_pessoas} humanos na área! Isso é uma reunião ou uma convenção de gente feliz? Vou chamar reforços!",
            f"{qtd_pessoas} pessoas passando! A rua virou excursão natalina e ninguém me convidou!",
            f"Meu radar contou {qtd_pessoas} humanos! Aposto que estão organizando uma festa sem me chamar. Imperdoável!",
            f"Uma multidão de {qtd_pessoas} pessoas! Se todo mundo trouxer um presente, talvez eu deixe o Natal acontecer. Talvez!"
        ])

    if qtd_pessoas >= 2:
        return random.choice([
            f"Formação de quadrilha natalina! Vejo {qtd_pessoas} humanos na área, liderados pelo suspeito de roupa {cor_roupa}! Vieram atacar a bandeja de rabanada?!",
            f"{qtd_pessoas} humanos juntos! Aposto que estão falando de mim. Continuem, adoro ser o assunto!",
            f"Dupla ou grupo detectado! Estão passeando ou planejando salvar o Natal? Se for a segunda opção, estou de olho!",
            f"Olha o grupinho! Todo mundo junto, todo mundo conversando e ninguém trouxe um lanche para o Grinch!"
        ])

    # 9. FRASES GERAIS COM ROUPA
    return random.choice([
        f"{interj} Scanner do Grinch concluído! Humano de roupa {cor_roupa} flagrado na mira! Diagnóstico: dez por cento espírito natalino e noventa por cento fome de farofa!",
        f"Ei, você aí de roupa {cor_roupa}! Achou que eu era o Papai Noel?! Sou o Grinch disfarçado, e pela sua cara você coloca uva-passa até no arroz!",
        f"{interj} Criatura de roupa {cor_roupa} parada na minha frente! Sorria pro print da IA ou seu único presente vai ser um par de meias brancas!",
        f"Mais um humano de roupa {cor_roupa} passando! A humanidade não para e minha vontade de trabalhar continua desaparecida!",
        "Atenção, moradores! O Grinch está de olho. Quem demonstrar felicidade excessiva será devidamente investigado!",
        "Mais um dia vigiando a rua! Eu podia estar roubando o Natal, mas estou aqui contando gente. Que carreira maravilhosa!",
        "O Papai Noel entrega presentes, eu entrego comentários desnecessários. Cada um trabalha com o que sabe!",
        "Detectei movimento! Minha paciência acabou, meu café esfriou e o Natal continua ameaçando acontecer!",
        "Sorria para a câmera! Não porque eu goste de você, mas porque preciso de provas para minha lista de malcriados!",
        "A rua está cheia, o Natal está chegando e eu continuo sem receber participação nos lucros!",
        "Se você veio trazer o espírito natalino, pode deixar na calçada. Não estou aceitando encomendas!",
        "Estou monitorando tudo! Carros, pessoas e cachorros. Só não consigo monitorar quem foi que comeu minha última rabanada!",
        "Atenção! Mais um ser humano vivendo sua vida normalmente. Que comportamento suspeito!",
        "Meu trabalho é vigiar a rua e estragar o Natal. Finalmente uma profissão que combina com minhas habilidades!",
        "Passou, olhou e foi embora. Nem um presente, nem uma rabanada. A humanidade realmente me decepciona!"
    ])

# ==============================================================================
# SÍNTESE DE VOZ NEURAL (PT-BR)
# ==============================================================================
async def sintetizar_voz_grinch_ptbr(texto):
    if not TEM_EDGE_TTS:
        return None
    # Limpa caracteres especiais que possam travar o streaming SSML
    texto_limpo = texto.replace('"', '').replace("'", "").replace("*", "").replace("`", "").strip()
    if not texto_limpo:
        return None
    # pt-BR-AntonioNeural é a voz humana masculina ideal do Grinch
    vozes = ["pt-BR-AntonioNeural", "pt-BR-ThalitaMultilingualNeural"]
    for voz in vozes:
        try:
            log_terminal("VOZ PT-BR", f"Sintetizando voz neural humana com '{voz}'...")
            comunicador = edge_tts.Communicate(text=texto_limpo, voice=voz, rate="+6%", pitch="-8Hz")
            async def _obter_chunks():
                chunks = b""
                async for chunk in comunicador.stream():
                    if chunk["type"] == "audio":
                        chunks += chunk["data"]
                return chunks
            # 12 segundos de timeout para garantir que a voz de alta fidelidade chegue completa
            audio_bytes = await asyncio.wait_for(_obter_chunks(), timeout=12.0)
            if audio_bytes and len(audio_bytes) > 2000:
                log_terminal("VOZ PT-BR", f"Voz neural gerada com sucesso ({len(audio_bytes)} bytes)!")
                return "data:audio/mp3;base64," + base64.b64encode(audio_bytes).decode("utf-8")
        except Exception as e:
            log_terminal("AVISO VOZ", f"Tentativa na voz {voz} ({type(e).__name__}): {e}")
    return None

# ==============================================================================
# GEMINI VISION API (ONLINE)
# ==============================================================================
def consultar_gemini_vision(jpeg_bytes, resumo_yolo, ctx=None):
    global MODELO_GEMINI_VALIDADO
    if not GEMINI_API_KEY:
        return None, "Variável GEMINI_API_KEY está vazia"

    starter_sorteado = random.choice(INTERJEICOES_GRINCH)
    b64_img = base64.b64encode(jpeg_bytes).decode("utf-8")

    contexto_str = ""
    if ctx:
        contexto_str = (
            f"\nCONTEXTO TEMPORAL E SITUAÇÃO REAL NA RUA:\n"
            f"- Horário: {ctx.get('periodo', '')} ({ctx.get('clima_horario', '')})\n"
            f"- Situação da pessoa: {ctx.get('direcao_atual', 'em trânsito')}\n"
            f"- Pedestre nº {ctx.get('pedestre_num', 1)} avistado na sessão.\n"
        )
        if ctx.get('eh_retorno'):
            contexto_str += f"- FLAGRANTE DE RETORNO: Essa mesma pessoa passou por aqui há {ctx.get('minutos_desde_ida', 5)} minutos e agora está VOLTANDO! Zombe com deboche afiado sobre ela ter ido e voltado!\n"
        if ctx.get('tempo_parada_seg', 0) >= 8:
            contexto_str += f"- FLAGRANTE DE ESTÁTICA: A pessoa está PLANTADA na calçada encarando o nada há {ctx.get('tempo_parada_seg', 0)} segundos! Zombe dela estar travada aí!\n"
        if ctx.get('eh_invasao_portao'):
            contexto_str += "- ALERTA MAXIMO DE INVASAO DO PORTAO: Essa pessoa esta praticamente invadindo a entrada do meu portao! Mande ela circular imediatamente com autoridade comica e ranzinza!\n"
        if ctx.get('tem_pet'):
            contexto_str += "- FLAGRANTE DE PET: A pessoa esta com cachorro/gato! Fale com o cachorro com carinho (lembrando seu cao Max) e zombe do dono com total deboche!\n"
        if ctx.get('tem_celular'):
            contexto_str += "- FLAGRANTE DE CELULAR: A pessoa esta grudada na tela do celular! Zombe do vicio dela em telas brilhantes e falta de atencao na rua!\n"
        if ctx.get('tem_sacola'):
            contexto_str += "- FLAGRANTE DE COMPRAS: A pessoa esta cheia de sacolas/mochila! Zombe do consumismo desesperado de presentes de Natal!\n"

    prompt = (
        "Você é o Grinch (interpretado por Jim Carrey no clássico de Natal, extremamente teatral, ranzinza, sarcástico, observador e debochado) fingindo ser Papai Noel vigiando uma rua residencial no Brasil. "
        f"DETECTOR DE VISÃO: {resumo_yolo}. "
        f"{contexto_str}"
        f"REGRA MANDATÓRIA: Comece a frase OBRIGATORIAMENTE com a expressão sorteada: '{starter_sorteado}'. "
        "É ESTRITAMENTE PROIBIDO usar risadas prontas ou repetitivas como 'Hahaha', 'Haha', 'Hehehe' ou 'Rsrs'. "
        "Crie UMA frase curta e hilária (máximo 28 palavras) em Português do Brasil (pt-BR), "
        "comentando especificamente sobre o que a pessoa está fazendo AGORA na rua com muito sarcasmo."
    )
    payload_bytes = json.dumps({
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}}
            ]
        }]
    }).encode("utf-8")

    lista_teste = [MODELO_GEMINI_VALIDADO] + [m for m in MODELOS_CANDIDATOS if m != MODELO_GEMINI_VALIDADO] if MODELO_GEMINI_VALIDADO else list(MODELOS_CANDIDATOS)

    ultimo_erro = "Nenhum modelo disponível"
    for nome_modelo in lista_teste:
        if not nome_modelo:
            continue
        try:
            inicio = time.time()
            log_terminal("LOG IA", f"Consultando API Gemini usando modelo '{nome_modelo}'...")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{nome_modelo}:generateContent?key={GEMINI_API_KEY}"
            req = urllib.request.Request(url, data=payload_bytes, headers={"Content-Type": "application/json"}, method="POST")

            with urllib.request.urlopen(req, timeout=8) as resp:
                duracao = round(time.time() - inicio, 2)
                resposta = json.loads(resp.read().decode("utf-8"))
                texto = resposta["candidates"][0]["content"]["parts"][0]["text"].strip().replace('"', '').replace("*", "")

                # Remove qualquer risada repetitiva tipo "Hahaha" que a IA possa teimar em colocar no início
                texto_baixo = texto.lower()
                for risada_chata in ["hahaha!", "hahaha,", "hahaha", "haha!", "haha,", "haha", "hehehe!", "hehehe,", "hehehe", "hehe!", "hehe", "kkk", "rsrs"]:
                    if texto_baixo.startswith(risada_chata):
                        substituto = random.choice(INTERJEICOES_GRINCH)
                        resto = texto[len(risada_chata):].strip().lstrip(",").lstrip("!").strip()
                        texto = f"{substituto} {resto}".strip()
                        break

                MODELO_GEMINI_VALIDADO = nome_modelo
                detalhe = f"Modelo '{nome_modelo}' respondeu em {duracao}s (HTTP 200)"
                log_terminal("LOG IA", f"SUCESSO ONLINE! {detalhe}")
                return texto, detalhe

        except urllib.error.HTTPError as he:
            corpo_erro = he.read().decode("utf-8", errors="ignore")
            try:
                msg_json = json.loads(corpo_erro).get("error", {}).get("message", corpo_erro[:90])
            except Exception:
                msg_json = corpo_erro[:90]
            ultimo_erro = f"HTTP {he.code} ({nome_modelo}): {msg_json}"
            log_terminal("AVISO IA", f"Modelo '{nome_modelo}' indisponível ({he.code}). Tentando próximo modelo...")
            if MODELO_GEMINI_VALIDADO == nome_modelo:
                MODELO_GEMINI_VALIDADO = None
            if he.code in (400, 403) and ("API_KEY" in corpo_erro.upper() or "PERMISSION_DENIED" in corpo_erro.upper()):
                break
        except Exception as e:
            ultimo_erro = f"Erro de conexão ({nome_modelo}): {str(e)}"
            log_terminal("ERRO IA", ultimo_erro)
            break

    return None, ultimo_erro



# ==============================================================================
# CLIMA REAL (OPEN-METEO) E LIVRO NEGRO DE REINCIDENTES
# ==============================================================================
CLIMA_ATUAL_INFO = {"temp": 27.0, "condicao": "Tempo quente e ensolarado"}
HISTORICO_REINCIDENTES = {}

def atualizar_clima_em_background():
    global CLIMA_ATUAL_INFO
    try:
        url = "https://api.open-meteo.com/v1/forecast?latitude=-23.55&longitude=-46.63&current=temperature_2m,relative_humidity_2m,weather_code&timezone=America%2FSao_Paulo"
        req = urllib.request.Request(url, headers={"User-Agent": "GrinchVigia/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            cur = data.get("current", {})
            t = cur.get("temperature_2m", 27.0)
            code_w = cur.get("weather_code", 0)
            cond = "Céu aberto" if code_w == 0 else ("Chuva / garoa" if code_w >= 50 else "Nublado")
            CLIMA_ATUAL_INFO = {"temp": round(float(t), 1), "condicao": cond}
            log_terminal("CLIMA", f"Clima atualizado: {CLIMA_ATUAL_INFO['temp']}°C ({cond})")
    except Exception as e:
        CLIMA_ATUAL_INFO = {"temp": 26.5, "condicao": "Clima de verão"}

def iniciar_thread_clima():
    def loop_clima():
        while True:
            atualizar_clima_em_background()
            time.sleep(1800)
    t = threading.Thread(target=loop_clima, daemon=True)
    t.start()

iniciar_thread_clima()

def registrar_reincidente(chave_alvo):
    chave = chave_alvo.lower().strip()
    if not chave or chave in {"misteriosa", "colorida"}:
        return 1
    HISTORICO_REINCIDENTES[chave] = HISTORICO_REINCIDENTES.get(chave, 0) + 1
    return HISTORICO_REINCIDENTES[chave]

# ==============================================================================
# GERADOR DE POSTERS E MOLDURAS 'PROCURADO PELO GRINCH' (SALVAMENTO EM DISCO)
# ==============================================================================
PASTA_FLAGRANTES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flagrantes_salvos")
os.makedirs(PASTA_FLAGRANTES, exist_ok=True)

def gerar_poster_procurado_grinch(frame_bgr, resumo_tags, frase_grinch, cor_roupa):
    h, w, _ = frame_bgr.shape
    poster = frame_bgr.copy()

    # Borda temática verde escura e dourada
    cv2.rectangle(poster, (0, 0), (w, h), (0, 180, 50), 6)
    cv2.rectangle(poster, (6, 6), (w-6, h-6), (0, 215, 255), 2)

    # Banner superior: PROCURADO PELO GRINCH
    cv2.rectangle(poster, (0, 0), (w, 42), (10, 50, 15), -1)
    cv2.putText(poster, "PROCURADO PELO GRINCH - SEGURANCA DE NATAL", (14, 28), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 120), 2)
    cv2.putText(poster, datetime.now().strftime("%d/%m/%Y %H:%M:%S"), (w - 175, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

    # Banner inferior para a frase sarcástica da IA
    cv2.rectangle(poster, (0, h - 52), (w, h), (15, 15, 20), -1)
    cv2.line(poster, (0, h - 52), (w, h - 52), (0, 215, 255), 2)

    frase_curta = frase_grinch if len(frase_grinch) <= 68 else (frase_grinch[:65] + "...")
    cv2.putText(poster, f'"{frase_curta}"', (14, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
    cv2.putText(poster, f"ALVO: ROUPA {cor_roupa.upper()} | {resumo_tags}", (14, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    # Salva em arquivo no disco
    nome_arquivo = f"flagrante_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    caminho_salvo = os.path.join(PASTA_FLAGRANTES, nome_arquivo)
    try:
        cv2.imwrite(caminho_salvo, poster, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        log_terminal("FLAGRANTE", f"Poster salvo em disco: flagrantes_salvos/{nome_arquivo}")
    except Exception as e:
        log_terminal("ERRO POSTER", f"Falha ao salvar poster: {e}")

    return poster

# ==============================================================================
# WEBSOCKET E PROCESSAMENTO DE FLAGRANTES
# ==============================================================================
clientes = set()
forcar_foto = False
processando_ia = False
tempo_bloqueio_ate = 0.0

async def ws_handler(websocket):
    global forcar_foto
    log_terminal("WEBSOCKET", "Navegador/Projetor conectado!")
    clientes.add(websocket)
    await websocket.send(json.dumps({
        "tipo": "info_sistema",
        "gemini_configurado": bool(GEMINI_API_KEY),
        "tts_instalado": TEM_EDGE_TTS
    }))
    try:
        async for message in websocket:
            dados = json.loads(message)
            if dados.get("acao") == "fotografar":
                log_terminal("GATILHO", "Disparo manual recebido pelo botão da tela!")
                forcar_foto = True
    except Exception:
        pass
    finally:
        clientes.discard(websocket)
        log_terminal("WEBSOCKET", "Navegador/Projetor desconectado.")

async def broadcast(mensagem_dict):
    if clientes:
        dados = json.dumps(mensagem_dict)
        await asyncio.gather(*(cliente.send(dados) for cliente in list(clientes)), return_exceptions=True)

async def processar_flagrante_em_background(frame_anotado, qtd_pessoas, cor_roupa, objetos_pt, centro_x, ctx=None):
    global processando_ia
    try:
        resumo_tags = f"Pessoas: {qtd_pessoas} | Roupa: {cor_roupa.upper()} | Itens: {', '.join(set(objetos_pt)) or 'nenhum'}"
        log_terminal("SCANNER", f"Iniciando análise do flagrante -> {resumo_tags}")

        await broadcast({"tipo": "escaneando", "resumo": resumo_tags})

        foto_print = frame_anotado.copy()
        cv2.rectangle(foto_print, (0, 0), (640, 36), (0, 0, 0), -1)
        cv2.putText(foto_print, f"GRINCH AI SCAN: {resumo_tags}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (57, 255, 20), 2)

        _, buffer_jpg = cv2.imencode(".jpg", foto_print, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        jpg_bytes = buffer_jpg.tobytes()
        b64_data_url = "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode("utf-8")

        frase_ia, detalhe_log = await asyncio.to_thread(consultar_gemini_vision, jpg_bytes, resumo_tags, ctx)
        if frase_ia:
            origem_ia = "GEMINI_API"
        else:
            origem_ia = "LOCAL_OFFLINE"
            frase_ia = gerar_frase_grinch_local_ptbr(qtd_pessoas, cor_roupa, objetos_pt)
            log_terminal("LOG IA", f"Frase gerada pelo MODO LOCAL (OFFLINE). Motivo: {detalhe_log}")

        gesto_sugerido = ctx.get('gesto_sugerido', 'APONTAR_DEDO') if ctx else 'APONTAR_DEDO'
        print("=" * 78)
        print(f"-> ORIGEM DA MENSAGEM : {origem_ia} ({detalhe_log})")
        print(f"-> GESTO TEATRAL 3D   : {gesto_sugerido}")
        print(f"-> FALA DO GRINCH     : {frase_ia}")
        print("=" * 78)

        audio_b64 = await sintetizar_voz_grinch_ptbr(frase_ia)

        poster_final = gerar_poster_procurado_grinch(frame_anotado, resumo_tags, frase_ia, cor_roupa)
        _, buffer_poster = cv2.imencode(".jpg", poster_final, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        b64_poster = "data:image/jpeg;base64," + base64.b64encode(buffer_poster.tobytes()).decode("utf-8")

        await broadcast({
            "tipo": "reacao_grinch",
            "foto": b64_poster,
            "frase": frase_ia,
            "audio": audio_b64,
            "origem_ia": origem_ia,
            "detalhe_log": detalhe_log,
            "cor_roupa": cor_roupa.upper(),
            "objetos": list(set(objetos_pt)) if objetos_pt else ["visitante"],
            "x": round(centro_x, 3),
            "gesto_sugerido": gesto_sugerido,
            "contexto_info": f"{ctx.get('periodo', '')} | {ctx.get('direcao_atual', '')}" if ctx else "",
            "eh_invasao_portao": bool(ctx.get('eh_invasao_portao', False)) if ctx else False,
            "eh_reincidente": bool(ctx.get('eh_reincidente', False)) if ctx else False,
            "vezes_passou": int(ctx.get('vezes_passou', 1)) if ctx else 1,
            "clima_temp": CLIMA_ATUAL_INFO['temp'],
            "clima_cond": CLIMA_ATUAL_INFO['condicao'],
            "livro_negro": dict(HISTORICO_REINCIDENTES),
            "hora": datetime.now().strftime("%H:%M:%S")
        })
        # Cooldown inteligente: tempo estimado de fala + 5 segundos de respiro
        duracao_fala_est = max(5.0, len(frase_ia.split()) * 0.45)
        tempo_bloqueio_ate = time.time() + duracao_fala_est + 5.0
        log_terminal("TEMPO", f"Fala em andamento ({duracao_fala_est:.1f}s). Próximo flagrante liberado em {duracao_fala_est + 5.0:.1f}s.")
    finally:
        processando_ia = False

def testar_host_porta(url, timeout=2.5):
    try:
        sem_esquema = url.split("://", 1)[-1]
        sem_auth = sem_esquema.split("@", 1)[-1]
        host_port = sem_auth.split("/", 1)[0]
        if ":" in host_port:
            host, port = host_port.split(":", 1)
            port = int(port)
        else:
            host, port = host_port, 554
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False

# ==============================================================================
# RASTREADOR DE MOVIMENTO DE VEÍCULOS (IGNORA CARROS PARADOS / ESTACIONADOS)
# ==============================================================================
class RastreadorMovimentoVeiculos:
    """
    Rastreia caixas de veículos entre os frames para diferenciar veículos
    em movimento daqueles estacionados/parados. Evita o hiperfoco e disparos
    repetitivos em carros parados na rua.
    """
    def __init__(self, limiar_movimento_px=18.0, tempo_confirmar_parado=2.0):
        self.limiar_movimento_px = limiar_movimento_px
        self.tempo_confirmar_parado = tempo_confirmar_parado
        self.veiculos = []

    def atualizar(self, lista_caixas_veiculos, agora):
        # Remove veículos não vistos há mais de 2.5 segundos
        self.veiculos = [v for v in self.veiculos if (agora - v['ultimo_visto']) < 2.5]

        novos_veiculos = []
        qtd_em_movimento = 0
        qtd_estacionados = 0
        cx_movimento_principal = None
        maior_area_movimento = 0

        for item in lista_caixas_veiculos:
            cx, cy, area, nome = item
            melhor_match = None
            menor_dist = 999999.0
            for v in self.veiculos:
                d = np.hypot(cx - v['cx'], cy - v['cy'])
                if d < menor_dist:
                    menor_dist = d
                    melhor_match = v

            # Se encontrou o mesmo veículo próximo (< 90px entre frames)
            if melhor_match is not None and menor_dist < 90.0:
                dt = max(agora - melhor_match['ultimo_visto'], 0.001)
                deslocou = menor_dist
                tempo_total = agora - melhor_match['primeiro_visto']

                melhor_match['cx'] = cx
                melhor_match['cy'] = cy
                melhor_match['ultimo_visto'] = agora
                melhor_match['deslocamento_acumulado'] += deslocou

                velocidade = deslocou / dt
                # Se o veículo moveu visivelmente entre frames ou acumulou deslocamento real
                if deslocou >= self.limiar_movimento_px or velocidade > 35.0:
                    melhor_match['em_movimento'] = True
                elif tempo_total >= self.tempo_confirmar_parado and melhor_match['deslocamento_acumulado'] < 25.0:
                    melhor_match['em_movimento'] = False

                if melhor_match['em_movimento']:
                    qtd_em_movimento += 1
                    if area > maior_area_movimento:
                        maior_area_movimento = area
                        cx_movimento_principal = cx
                else:
                    qtd_estacionados += 1

                novos_veiculos.append(melhor_match)
                self.veiculos.remove(melhor_match)
            else:
                # Veículo detectado pela primeira vez (inicia como estático)
                novo_v = {
                    'cx': cx,
                    'cy': cy,
                    'primeiro_visto': agora,
                    'ultimo_visto': agora,
                    'deslocamento_acumulado': 0.0,
                    'em_movimento': False
                }
                qtd_estacionados += 1
                novos_veiculos.append(novo_v)

        self.veiculos = novos_veiculos
        return qtd_em_movimento, qtd_estacionados, cx_movimento_principal

# ==============================================================================
# MEMÓRIA TEMPORAL E CONTEXTUAL DOS PASSANTES (FASE 1)
# ==============================================================================
class MemoriaPassantesGrinch:
    """
    Guarda o histórico e a memória contextual dos passantes na rua.
    Detecta idas e voltas (retornos), tempo que a pessoa fica parada,
    direção do deslocamento, horário real do dia e seleciona o gesto 3D ideal.
    """
    def __init__(self):
        self.total_pedestres_sessao = 0
        self.historico_passagens = []
        self.pessoa_atual = None

    def registrar_presenca_frame(self, cx_normalizado, cor_roupa, itens, agora):
        if self.pessoa_atual is None:
            self.total_pedestres_sessao += 1
            self.pessoa_atual = {
                'inicio': agora,
                'ultimo': agora,
                'pos_x_inicial': cx_normalizado,
                'pos_x_atual': cx_normalizado,
                'cor': cor_roupa,
                'itens': list(itens)
            }
        else:
            self.pessoa_atual['ultimo'] = agora
            self.pessoa_atual['pos_x_atual'] = cx_normalizado
            if cor_roupa != "misteriosa":
                self.pessoa_atual['cor'] = cor_roupa
            for it in itens:
                if it not in self.pessoa_atual['itens']:
                    self.pessoa_atual['itens'].append(it)

    def verificar_saida(self, agora):
        if self.pessoa_atual and (agora - self.pessoa_atual['ultimo'] > 3.0):
            tempo_permanencia = self.pessoa_atual['ultimo'] - self.pessoa_atual['inicio']
            dx = self.pessoa_atual['pos_x_atual'] - self.pessoa_atual['pos_x_inicial']
            direcao = "ESQUERDA_PARA_DIREITA" if dx > 0.12 else ("DIREITA_PARA_ESQUERDA" if dx < -0.12 else "PARADO")

            self.historico_passagens.append({
                'cor': self.pessoa_atual['cor'],
                'direcao': direcao,
                'hora': self.pessoa_atual['inicio'],
                'itens': list(self.pessoa_atual['itens']),
                'permanencia': tempo_permanencia
            })
            if len(self.historico_passagens) > 30:
                self.historico_passagens.pop(0)
            self.pessoa_atual = None

    def obter_contexto_inteligente(self, agora, cor_roupa, itens, cx_normalizado, eh_veiculo=False):
        hora_int = datetime.now().hour
        min_int = datetime.now().minute
        if 5 <= hora_int < 12:
            periodo = f"Manhã ({hora_int:02d}:{min_int:02d})"
            clima = "Início do dia, pessoas na padaria ou indo trabalhar"
        elif 12 <= hora_int < 18:
            periodo = f"Tarde ({hora_int:02d}:{min_int:02d})"
            clima = "Tarde movimentada, comércio de Natal"
        elif 18 <= hora_int < 23:
            periodo = f"Noite ({hora_int:02d}:{min_int:02d})"
            clima = "Noite, calçadas iluminadas, voltando do trabalho ou passeando"
        else:
            periodo = f"Madrugada ({hora_int:02d}:{min_int:02d})"
            clima = "Madrugada profunda, rua quieta e deserta, hora dos suspeitos"

        if eh_veiculo:
            return {
                'periodo': periodo,
                'clima_horario': clima,
                'direcao_atual': 'veículo em trânsito pela rua',
                'tempo_parada_seg': 0,
                'eh_retorno': False,
                'minutos_desde_ida': 0,
                'pedestre_num': self.total_pedestres_sessao,
                'gesto_sugerido': 'ESPIAR_TRANSITO'
            }

        tempo_parada = 0
        direcao_atual = "em trânsito pela calçada"
        if self.pessoa_atual:
            tempo_parada = int(agora - self.pessoa_atual['inicio'])
            dx = cx_normalizado - self.pessoa_atual['pos_x_inicial']
            if abs(dx) < 0.12 and tempo_parada >= 6:
                direcao_atual = f"PARADA na calçada há {tempo_parada} segundos encarando o nada"
            elif dx > 0.12:
                direcao_atual = "caminhando da esquerda para a direita"
            elif dx < -0.12:
                direcao_atual = "caminhando da direita para a esquerda"

        # Livro Negro de Reincidentes
        chave_reincidente = cor_roupa if cor_roupa != "misteriosa" else "pessoa suspeita"
        vezes_passou = registrar_reincidente(chave_reincidente)
        eh_reincidente = (vezes_passou >= 2)

        eh_retorno = False
        minutos_atras = 0
        for p in reversed(self.historico_passagens):
            delta_min = (agora - p['hora']) / 60.0
            if 0.8 <= delta_min <= 45.0:
                cor_bate = (cor_roupa != "misteriosa" and p['cor'] == cor_roupa)
                itens_bate = bool(set(itens) and set(itens).intersection(set(p['itens'])))
                if cor_bate or itens_bate:
                    eh_retorno = True
                    minutos_atras = int(delta_min)
                    break

        tem_celular = ("celular" in itens)
        tem_pet = ("cachorro" in itens or "gato" in itens)
        tem_sacola = ("mochila" in itens or "bolsa" in itens)
        tem_guarda_chuva = ("guarda-chuva" in itens)
        eh_invasao_portao = (0.25 <= cx_normalizado <= 0.85 and tempo_parada >= 2)

        if eh_invasao_portao:
            gesto_sugerido = "APONTAR_DEDO"
        elif eh_retorno:
            gesto_sugerido = "DEBOCHE_RETORNO" 
        elif "celular" in itens:
            gesto_sugerido = "FLAGRANTE_CELULAR"
        elif tempo_parada >= 8:
            gesto_sugerido = "APONTAR_DEDO"
        elif "cachorro" in itens or "gato" in itens:
            gesto_sugerido = "SIMPATIA_GRINCH"
        else:
            gesto_sugerido = random.choice(["APONTAR_DEDO", "CRUZAR_BRACOS", "DEBOCHE_RETORNO"])

        return {
            'periodo': periodo,
            'clima_horario': clima,
            'tempo_parada_seg': tempo_parada,
            'direcao_atual': direcao_atual,
            'eh_retorno': eh_retorno,
            'minutos_desde_ida': minutos_atras,
            'pedestre_num': self.total_pedestres_sessao,
            'gesto_sugerido': gesto_sugerido
        }

# ==============================================================================
# LOOP PRINCIPAL DE VIGILÂNCIA
# ==============================================================================
async def loop_vigia(camera_source):
    global forcar_foto, processando_ia
    cap = None
    fonte_atual = camera_source

    log_terminal("CÂMERA", f"Configuração de câmera: {fonte_atual}")

    # 1. Se for URL RTSP/HTTP, testa primeiro a porta de rede em 1.5s
    if str(fonte_atual).startswith("rtsp://") or str(fonte_atual).startswith("http://"):
        log_terminal("CÂMERA", "Testando alcance da câmera na rede local...")
        if not testar_host_porta(fonte_atual, timeout=1.5):
            log_terminal("AVISO", f"Câmera RTSP inacessível no IP indicado (timeout 1.5s).")
        else:
            try:
                log_terminal("CÂMERA", "Conectando stream RTSP via VLC...")
                cap = VLCVideoCapture(fonte_atual, width=640, height=360)
                inicio = time.time()
                conectou = False
                while time.time() - inicio < 5.0:
                    ret, _, _ = cap.read()
                    if ret:
                        conectou = True
                        log_terminal("CÂMERA", "Vídeo RTSP conectado e fluindo via VLC!")
                        break
                    await asyncio.sleep(0.1)

                if not conectou:
                    log_terminal("AVISO", "Stream RTSP via VLC não respondeu em 5s. Tentando via OpenCV...")
                    cap.release()
                    cap = OpenCVVideoCapture(fonte_atual, width=640, height=360)
                    inicio = time.time()
                    while time.time() - inicio < 4.0:
                        ret, _, _ = cap.read()
                        if ret:
                            conectou = True
                            log_terminal("CÂMERA", "Vídeo RTSP conectado e fluindo via OpenCV!")
                            break
                        await asyncio.sleep(0.1)

                if not conectou:
                    log_terminal("AVISO", f"Não foi possível obter imagem da câmera RTSP ({fonte_atual}).")
                    if cap: cap.release()
                    cap = None
            except Exception as e:
                log_terminal("AVISO", f"Erro no driver VLC/OpenCV: {e}")
                if cap: cap.release()
                cap = None

    # 2. Se for webcam local ou se RTSP falhou, usa OpenCV na Webcam
    if cap is None:
        log_terminal("CÂMERA", "Ativando WEBCAM local (índice 0)...")
        cap = OpenCVVideoCapture(0, width=640, height=360)
        inicio = time.time()
        while time.time() - inicio < 5.0:
            ret, _, _ = cap.read()
            if ret:
                log_terminal("CÂMERA", "Webcam local conectada e pronta!")
                break
            await asyncio.sleep(0.1)

    rastreador_veiculos = RastreadorMovimentoVeiculos(limiar_movimento_px=18.0, tempo_confirmar_parado=2.0)
    memoria_passantes = MemoriaPassantesGrinch()
    ultimo_disparo = 0
    INTERVALO_ENTRE_FOTOS = 22.0
    frames_com_alvo = 0
    contador_loop = 0
    ultima_anotacao = None
    objetos_atuais = []
    qtd_pessoas_atual = 0
    cor_roupa_atual = "misteriosa"
    centro_x_atual = 0.5
    veiculos_em_movimento = 0
    veiculos_estacionados = 0

    try:
        while True:
            ret, frame, _ = cap.read()
            if not ret or frame is None:
                await asyncio.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            contador_loop += 1
            agora = time.time()

            if contador_loop % 2 == 0 or ultima_anotacao is None:
                results = model(frame, verbose=False, conf=0.40)
                ultima_anotacao = results[0].plot()

                boxes = results[0].boxes
                objetos_atuais = []
                qtd_pessoas_atual = 0
                maior_area_pessoa = 0
                caixas_veiculos = []

                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        nome_en = model.names[cls_id]
                        nome_pt = TRADUCAO_OBJETOS.get(nome_en, nome_en)
                        objetos_atuais.append(nome_pt)
                        xyxy = box.xyxy[0].cpu().numpy()
                        w_box = float(xyxy[2] - xyxy[0])
                        h_box = float(xyxy[3] - xyxy[1])
                        area = w_box * h_box
                        cx_box = float((xyxy[0] + xyxy[2]) / 2.0)
                        cy_box = float((xyxy[1] + xyxy[3]) / 2.0)

                        if nome_en == "person":
                            qtd_pessoas_atual += 1
                            if area > maior_area_pessoa:
                                maior_area_pessoa = area
                                cor_roupa_atual = descobrir_cor_roupa(frame, xyxy)
                                centro_x_atual = float(cx_box / frame.shape[1])
                        elif nome_pt in {"carro", "ônibus", "caminhão", "moto", "bicicleta"}:
                            caixas_veiculos.append((cx_box, cy_box, area, nome_pt))

                # Atualiza rastreamento de veículos (movimento vs estacionados)
                veiculos_em_movimento, veiculos_estacionados, cx_movimento = rastreador_veiculos.atualizar(caixas_veiculos, agora)

                # Atualiza memória de passantes (permanência e idas/voltas)
                if qtd_pessoas_atual > 0:
                    memoria_passantes.registrar_presenca_frame(centro_x_atual, cor_roupa_atual, list(objetos_atuais), agora)
                else:
                    memoria_passantes.verificar_saida(agora)

            frame_exibicao = ultima_anotacao.copy()
            tempo_restante = max(0, int(INTERVALO_ENTRE_FOTOS - (agora - ultimo_disparo)))

            # Alvos ativos que disparam fotos automaticamente:
            # 1. Pessoas ou animais sempre disparam
            tem_humano_ou_pet = (qtd_pessoas_atual > 0) or ("cachorro" in objetos_atuais) or ("gato" in objetos_atuais)
            # 2. Veículos SÓ disparam se estiverem em MOVIMENTO! Carros estacionados/parados são ignorados.
            tem_veiculo_movimento = (veiculos_em_movimento > 0)

            tem_alvo = tem_humano_ou_pet or tem_veiculo_movimento

            if tem_alvo:
                frames_com_alvo += 1
                if qtd_pessoas_atual == 0 and cx_movimento is not None:
                    centro_x_atual = float(cx_movimento / frame.shape[1])

                if contador_loop % 4 == 0:
                    alvos_ativos = [obj for obj in set(objetos_atuais) if obj in {"humano", "cachorro", "gato"}]
                    if tem_veiculo_movimento:
                        alvos_ativos.append("veículo em trânsito")
                    asyncio.create_task(broadcast({"tipo": "olhar", "x": round(centro_x_atual, 3), "alvos": alvos_ativos or ["movimento"]}))
            else:
                frames_com_alvo = max(0, frames_com_alvo - 1)
                centro_x_atual = 0.5  # Olha para a frente no centro quando a cena estiver parada

            pode_disparar = (not processando_ia) and (agora >= tempo_bloqueio_ate) and (agora - ultimo_disparo >= INTERVALO_ENTRE_FOTOS)
            if (pode_disparar and frames_com_alvo >= 8) or (forcar_foto and not processando_ia):
                forcar_foto = False
                frames_com_alvo = 0
                ultimo_disparo = agora
                processando_ia = True

                # Prepara lista de objetos para o relatório do scanner
                objetos_para_analise = list(objetos_atuais)
                if qtd_pessoas_atual == 0 and tem_veiculo_movimento:
                    objetos_para_analise.append("em movimento na rua")

                eh_veiculo_puro = (qtd_pessoas_atual == 0 and tem_veiculo_movimento)
                ctx = memoria_passantes.obter_contexto_inteligente(
                    agora, cor_roupa_atual, list(objetos_atuais), centro_x_atual, eh_veiculo=eh_veiculo_puro
                )

                asyncio.create_task(processar_flagrante_em_background(
                    ultima_anotacao.copy(),
                    qtd_pessoas_atual,
                    cor_roupa_atual,
                    objetos_para_analise,
                    centro_x_atual,
                    ctx=ctx
                ))

            modo_str = MODELO_GEMINI_VALIDADO or ("API GEMINI" if GEMINI_API_KEY else "LOCAL OFFLINE")
            if processando_ia:
                status_txt = f"PROCESSANDO ({modo_str})..."
                status_cor = (0, 255, 255)
            elif tem_alvo:
                status_txt = f"FLAGRANTE EM: {tempo_restante}s | Alvo Ativo!" if tempo_restante > 0 else "FOTOGRAFANDO ALVO..."
                status_cor = (0, 255, 0)
            elif veiculos_estacionados > 0:
                status_txt = f"VIGIANDO... ({veiculos_estacionados} veiculo(s) parado(s) ignorado(s))"
                status_cor = (0, 200, 255)
            else:
                status_txt = "RADAR VAZIO (Aguardando movimento)"
                status_cor = (180, 180, 180)

            cv2.putText(frame_exibicao, status_txt, (12, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_cor, 2)
            cv2.imshow("Grinch Vigia IA - PT-BR (ESPACO = Foto | Q = Sair)", frame_exibicao)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord('q'):
                break
            elif tecla == ord(' '):
                forcar_foto = True

            await asyncio.sleep(0.01)
    finally:
        if cap:
            cap.release()
        cv2.destroyAllWindows()

# ==============================================================================
# EXECUÇÃO PRINCIPAL
# ==============================================================================
async def main():
    parser = argparse.ArgumentParser(description="O Grinch Vigia de Natal - Monitoramento com IA")
    parser.add_argument("--camera", "--cam", default=None, help="Fonte de vídeo: URL RTSP, índice da webcam (ex: 0) ou arquivo de vídeo")
    parser.add_argument("--webcam", action="store_true", help="Força o uso direto da webcam integrada (índice 0)")
    parser.add_argument("--porta-web", type=int, default=8000, help="Porta do servidor HTTP para a interface 3D (padrão: 8000)")
    args = parser.parse_args()

    if args.webcam:
        camera_escolhida = 0
    elif args.camera is not None:
        camera_escolhida = args.camera
    else:
        camera_escolhida = os.environ.get("CAMERA_SOURCE", DEFAULT_RTSP_URL)

    # 1. Inicia o servidor web embutido para o 3D (evita erro de CORS)
    threading.Thread(target=iniciar_servidor_web, args=(args.porta_web,), daemon=True).start()

    # 2. Inicia o WebSocket para comunicação em tempo real
    log_terminal("DICA", f"Abra no navegador/projetor: http://localhost:{args.porta_web}")

    try:
        ws_server = await websockets.serve(ws_handler, "0.0.0.0", 8765, max_size=25 * 1024 * 1024)
        log_terminal("REDE", "Servidor WebSocket ativo em ws://0.0.0.0:8765")
    except Exception as e:
        log_terminal("AVISO", f"Falha ao vincular 0.0.0.0 ({e}). Usando localhost...")
        ws_server = await websockets.serve(ws_handler, "localhost", 8765, max_size=25 * 1024 * 1024)
        log_terminal("REDE", "Servidor WebSocket ativo em ws://localhost:8765")

    try:
        await loop_vigia(camera_escolhida)
    finally:
        ws_server.close()
        await ws_server.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
