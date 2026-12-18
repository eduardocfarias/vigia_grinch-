# Vigia Grinch

Um agente pessoal ranzinza que vigia a rua, reconhece quem passa e comenta tudo com deboche, em português, com voz e gesto 3D.

Ele nasceu numa garagem no Rio de Janeiro, vigiando a calçada de verdade por uma câmera. Na semana do Hack-mas 2026, da Fly.io, ele ganha uma casa na nuvem: roda num Sprite, chama o Gemini por um conector, sem a chave da API entrar na máquina, e recebe qualquer visitante pela webcam do navegador.

## O que ele faz

- Detecta pessoas, cachorros, carros, celulares e mochilas com YOLOv8.
- Descobre a cor da roupa de quem passa e usa isso no deboche.
- Lembra quem já passou, quem voltou minutos depois e quem ficou plantado na calçada. Livro negro de reincidentes incluído.
- Sabe a hora do dia e o clima real, e usa os dois na frase.
- Gera a frase do Grinch com Gemini Vision. Se a API cair, um gerador local offline assume e ele continua falando.
- Fala em voz neural em português brasileiro e reage com gesto no modelo 3D.
- Salva o flagrante como poster "Procurado pelo Grinch".

## Como rodar na garagem

1. Instale as dependências: `pip install ultralytics opencv-python websockets edge-tts python-vlc`
2. Copie `.env.example` para `.env` e preencha sua chave do Gemini e o endereço da sua câmera. Sem chave, ele roda no modo local offline.
3. Rode `python vigia_grinch.py` para a câmera da rua, ou `python vigia_grinch.py --webcam` para testar com a webcam.
4. Abra `http://localhost:8000` no navegador ou no projetor. Espaço tira foto manual, Q sai.

## Privacidade

Na versão pública, a foto do visitante é analisada na hora e não fica guardada. Na garagem, os flagrantes ficam só no computador do dono da câmera.

## Créditos

O modelo 3D do Grinch é baseado em "the Grinch", de toro ardido modelos 3d, no Sketchfab, licenciado em CC-BY-4.0: https://sketchfab.com/3d-models/the-grinch-baa71ab1503f4ddf8b2f19fdd7e10a78

Feito por Eduardo Farias, cardiopata, maratonista e triatleta, com a ajuda de uma organização binária elétrica.
