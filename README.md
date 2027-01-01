# Dungeon Rampage Bot

Bot externo baseado em visão computacional e Máquina de Estados Hierárquica (FSM) para automatizar fases solo no *Dungeon Rampage* (Steam).

## Arquitetura

O bot opera em um loop contínuo dividido em quatro módulos:

- `src/capture/`:
  - `screen.py`: captura de tela em alta taxa de quadros (`dxcam` / `mss`) e acompanhamento da janela do jogo.
  - `windows.py`: consulta às janelas e aos monitores do Windows.
  - `chooser.py`: escolha da janela no terminal quando há mais de uma.
- `src/vision/`:
  - `screens.py`: detecção de telas fixas (`TOWN`, `WORLD_MAP`, `CONFIRM_DUNGEON`, `VICTORY`, `KNOCKED_OUT`) via OpenCV *template matching*.
  - `hud.py`: leitura de HP, Mana, barra de Rampage (HSV) e Nível/XP.
  - `detector.py`: detecção de inimigos, loot e obstáculos via YOLO.
  - `navigator.py`: grade 2D de obstáculos e caminho A* local até o alvo ou a saída, com 8 raios como reserva.
  - `floor.py` e `floor_segmenter.py`: modelo que reconhece o chão andável. Sem ele, o `navigator.py` usa os contornos do cenário.
  - `odometry.py`: posição do personagem no mapa pelo deslocamento da câmera e memória das áreas visitadas na fase.
  - `passages.py`: reconhecimento de pontes de madeira, arcos e portões da coroa, que a máscara de obstáculos confundiria com parede.
  - `spikes.py`: armadilhas de espinhos, atravessadas só com os espinhos recolhidos.
  - `barriers.py`: obstáculos quebráveis, como caixotes. Sem área nova alcançável, o bot golpeia os que fecham o caminho.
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
- `src/input/`: envio de comandos de teclado (`pydirectinput`) e de mouse em qualquer monitor (`SendInput`), com proteção de *kill switch* (`F12`).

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

Se o jogo deixar de registrar golpes ou poções, aumente `input.tap_seconds` em `config/settings.yaml`: é quanto tempo
essas teclas ficam apertadas.

Para conferir a captura e as coordenadas dos cliques sem enviar nada ao jogo:

```powershell
python -m src.main --dry-run
```

### Janela e monitor do jogo

O jogo pode ficar em qualquer monitor, e a janela pode ser movida ou redimensionada com o bot rodando.

- O bot procura as janelas do `.exe` definido em `window.process_name`, em `config/settings.yaml`. Se não houver
  nenhuma, procura pelo título exato em `window.title`.
- Com uma janela só, ela é usada direto. Com mais de uma, o terminal lista título, programa, monitor e tamanho, e
  você digita o número. `F12` ou `ESC` cancelam a escolha.
- Se o `.exe` tiver outro nome, use `--choose-window` para escolher entre todas as janelas abertas:

```powershell
python -m src.main --choose-window
```

A opção também vale para `src.debug_overlay` e `src.tools.collect_dataset`. No overlay, cancele a escolha com `ESC`.

O bot não troca de janela enquanto a escolhida existir: minimizada, ele espera por ela. Se o jogo for fechado, ele
solta as teclas e volta a procurar, perguntando de novo se achar mais de uma.

Cada clique só é enviado se o ponto estiver dentro da janela do jogo, com ela em foco e sem outra janela por cima.
Caso contrário, o motivo aparece no log e o bot tenta de novo depois.

A captura usa o `dxcam` no monitor em que o jogo está. O `mss` assume quando a janela fica entre dois monitores, sai
em parte da tela ou o `dxcam` falha.

### Overlay de diagnóstico

Para ver em tempo real as detecções, a grade de obstáculos, o caminho A*, a posição estimada e as áreas
visitadas (azul) e de fronteira (verde), somente leitura:

```powershell
python -m src.debug_overlay
```

## Diagnóstico das partidas

Cada partida fica gravada em uma pasta de `logs/runs/`, com:

- `run.log`: as mensagens do console.
- `frames.jsonl`: uma linha por frame com estado, posição, direção, vida, inimigos, destino, espinhos conhecidos,
  faixas de fogo, barreiras abertas e abandonadas e se a grade veio do modelo de chão (`modelo`) ou dos contornos (`contornos`).
- `images/`: a tela limpa a cada 0,75 s. O nome é o segundo da partida.
- `run.json`, `summary.json` e `resumo.txt`: resultado, duração, tempo em cada estado, trechos parados, perdas de vida
  e o que havia por perto.

A partida começa ao entrar na fase e termina em vitória, derrota ou interrupção (bot encerrado ou volta à cidade).
Para juntar várias em uma tabela, com fases concluídas, mortes e travamentos por causa:

```powershell
python -m src.tools.run_report --last 10
```

Use `--run <parte do nome>` para ver o resumo completo de uma partida e `--all` para incluir as de `--dry-run` e
`--macro-only`.

- As causas são deduzidas do que havia em volta do personagem. Com duas coisas por perto, as duas aparecem, como em
  `espinhos+inimigos`.
- As perdas de vida dependem da leitura da barra de vida. Se ela errar, a causa sai do que havia por perto no fim.
- A fase mostrada é a que o bot acredita estar jogando. Se ele for iniciado dentro de outra, o nome sai errado.

A gravação roda em uma thread à parte, e uma falha nela não para o bot. Ao passar de 3 GB de imagens, as das partidas
mais antigas são apagadas, mas os dados e logs ficam. Os limites estão na seção `run_recorder` de
`config/settings.yaml`. As imagens mostram o nome do personagem e podem mostrar o chat: confira antes de publicá-las.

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

## Modelo do chão

O modelo diz ao bot onde dá para pisar e fica em `models/floor.pt`, fora do git. Foi treinado só com a Knight
Fortress. Para desligá-lo e voltar à grade de contornos, use `floor_model.enabled: false` em `config/settings.yaml`.

Para melhorá-lo com partidas novas:

```powershell
python -m src.tools.floor_dataset --redo                      # escolhe imagens e gera rascunhos; não apaga correções
python -m src.tools.floor_annotator --only knight_fortress    # corrige os rascunhos em uma janela local
python -m src.tools.train_floor                               # compara com a grade por partida e treina
```

As imagens e máscaras ficam em `dataset/floor_seg/`. A comparação usa só máscaras corrigidas e sempre testa em
partidas que ficaram fora do treino.

## Testes

```powershell
python -m pytest
```
