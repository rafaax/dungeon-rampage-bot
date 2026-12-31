# Dungeon Rampage Bot

Bot externo baseado em visão computacional e Máquina de Estados Hierárquica (FSM) para automatizar fases solo no *Dungeon Rampage* (Steam).

## Arquitetura

O bot opera em um loop contínuo dividido em quatro módulos:

- `src/capture/`: captura de tela em alta taxa de quadros (`dxcam` / `mss`) e rastreamento da janela do jogo.
- `src/vision/`:
  - `screens.py`: detecção de telas fixas (`TOWN`, `WORLD_MAP`, `CONFIRM_DUNGEON`, `VICTORY`, `KNOCKED_OUT`) via OpenCV *template matching*.
  - `hud.py`: leitura de HP, Mana, barra de Rampage (HSV) e Nível/XP.
  - `detector.py`: detecção de inimigos, loot e obstáculos via YOLO.
  - `navigator.py`: grade 2D de obstáculos e caminho A* local até o alvo ou a saída, com 8 raios como reserva.
  - `odometry.py`: posição do personagem no mapa pelo deslocamento da câmera e memória das áreas visitadas na fase.
  - `passages.py`: reconhecimento de pontes de madeira, arcos e portões da coroa, que a máscara de obstáculos confundiria com parede.
  - `spikes.py`: armadilhas de espinhos, atravessadas só com os espinhos recolhidos.
  - `decoys.py`: descarta enfeites que o detector confunde com inimigos, como pilhas de caveiras.
  - `fire.py`: lançadores de fogo e a faixa que o jato alcança.
  - `exit_gate.py`: portão da caveira, a saída que conclui a fase depois do chefe.
  - `trail.py`: rastro do caminho andado, para voltar até onde ficou área inexplorada.
  - `wall_memory.py`: memória das paredes escondidas pelo corpo do personagem, acompanhadas pelo deslocamento da câmera.
  - `overlay.py`: desenho das anotações de diagnóstico, usado pelo overlay e pelo gravador de travamentos.
  - `stuck.py`: detecção de travamento em paredes/obstáculos quando a câmera não se desloca.
- `src/fsm/`:
  - `macro.py`: fluxo fora de combate (cidade, seleção de dungeon, voltar fase em caso de mortes consecutivas, avançar fase após farm).
  - `micro.py`: fluxo em combate (atacar com `J`/`K`/`L`, recuar/curar com `1`/`2`, coletar loot, ignorar itens que não somem ao toque, explorar e contornar obstáculos).
- `src/input/`: envio de comandos de teclado e mouse (`pydirectinput`) com proteção de *kill switch* (`F12`).

## Pré-requisitos

- Windows 10/11
- Python 3.10+
- *Dungeon Rampage* configurado em modo janela com resolução fixa (padrão `1280x720`)

## Instalação

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Execução

```powershell
python -m src.main
```

Pressione **`F12`** a qualquer momento para encerrar o bot imediatamente.

Para ver em tempo real as detecções, a grade de obstáculos, o caminho A*, a posição estimada e as áreas
visitadas (azul) e de fronteira (verde), somente leitura:

```powershell
python -m src.debug_overlay
```

## Diagnóstico de travamentos

Durante a execução, o bot salva um snapshot anotado em `logs/stuck/stuck_<data>_<estado>.jpg` quando passa mais
de 4 segundos andando sem sair do lugar ou quando precisa se destravar 2 vezes em até 8 segundos. A imagem mostra
o estado, o motivo, a posição estimada, a HUD, as detecções, a grade com o caminho A* e a direção comandada.

Há no mínimo 10 segundos entre snapshots e só os 50 mais recentes são mantidos. Para ajustar esses valores ou
desligar o gravador (`enabled: false`), edite a seção `stuck_recorder` em `config/settings.yaml`.

## Imagens para treino

Durante a execução, o bot guarda frames limpos em `dataset/raw_auto/`, sem nada desenhado por cima, a cada trecho
andado e em todo travamento. Cada `.jpg` tem um `.json` de mesmo nome com o estado, a posição, a vida e as detecções
do momento. Ao chegar a 1500 imagens, a coleta para. Os limites ficam na seção `frame_collector` de
`config/settings.yaml`.

As imagens mostram o nome do personagem e podem mostrar o chat e avisos de amigos: confira antes de publicá-las.

## Testes

```powershell
python -m pytest
```
