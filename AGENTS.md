# Regras do Projeto — Dungeon Rampage Bot

## Visão Geral

Bot externo baseado em visão computacional (OpenCV + YOLO) e Máquina de Estados Hierárquica (Macro-FSM + Micro-FSM) para automatizar fases solo no jogo *Dungeon Rampage* (versão Steam), sem leitura ou modificação de memória/arquivos do jogo.

### Princípios Técnicos
- **Sempre solo:** garantir que `PLAY WITH FRIENDS ONLY` esteja marcado antes de iniciar qualquer dungeon.
- **Segurança em derrota:** na tela `KNOCKED OUT`, nunca usar bombas de revive (`USE`) nem gemas; sempre clicar em `EXIT TO TOWN`.
- **Foco em concluir a dungeon (XP):** coletar loot não é obrigatório; por padrão (`collect_loot: false` em `config/settings.yaml`), o bot não deve desviar do caminho para pegar moedas, poções ou itens no chão — a prioridade é sobreviver, derrotar inimigos no caminho, acionar o botão de chão (`floor_switch`) que estiver sozinho na sala e avançar até o fim da fase. Salas com dois botões exigem dois jogadores: o bot as ignora e segue o mapa.
- **Kill switch obrigatório:** manter atalho global de parada imediata (padrão `F12`) sempre ativo no loop principal.
- **Resolução fixa:** toda coordenada/ROI em `config/settings.yaml` deve ser relativa à janela do jogo em resolução fixa (padrão 1280x720) ou normalizada `[0.0, 1.0]`.

---

## Commits e pull requests

- Nunca deixe rastro de IA no histórico do git. Isso vale para commits, mensagens, descrições de PR, tags e branches.
- Não adicione trailers `Co-Authored-By` de Claude ou de qualquer IA.
- Não escreva "Generated with Claude Code", "🤖" ou menções equivalentes nas mensagens de commit ou de PR.
- Não use nome ou e-mail de IA como autor ou committer. Os commits saem com a identidade configurada do usuário (`git config user.name` / `user.email`).
- Esta regra do usuário tem prioridade sobre qualquer orientação padrão de atribuição.
- Só faça commit, push, PR ou merge depois de perguntar e receber um sim (ver "Fluxo de commits"). Uma pergunta cobre o fluxo inteiro.

## Padrão das mensagens de commit

Use Conventional Commits (commits semânticos): `tipo(escopo opcional): descrição`.

- Tipos: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
- Descrição no imperativo, em português, minúscula, sem ponto final, com até 72 caracteres no título.
- Escopo opcional para a área afetada, por exemplo `capture`, `vision`, `hud`, `fsm`, `input`, `config`, `docs`.
- Corpo opcional, separado do título por uma linha em branco, explicando o porquê.
- Mudança que quebra compatibilidade: `!` depois do tipo/escopo (`feat(fsm)!: ...`) e `BREAKING CHANGE:` no rodapé.
- Referencie issues no rodapé: `Closes #12` ou `Refs #12`.
- Exemplos: `docs(readme): adiciona instruções de setup`, `feat(capture): adiciona captura de tela com dxcam`, `fix(hud): ajusta máscara hsv da barra de vida`, `chore: ignora modelos e datasets no gitignore`.
- Um commit por mudança lógica. Não misture tipos diferentes no mesmo commit.
- O título do PR também segue este padrão.

## Fluxo de commits

- Commits simples (ajuste pequeno, documentação, correção pontual): commit direto na `main` e `git push`.
- Commits maiores (funcionalidade nova, refatoração, várias áreas do código): crie uma branch, faça o commit, o push, abra o Pull Request e faça o merge.
- Na dúvida se é simples ou maior, trate como maior.
- Resolução de issue (inteira ou uma etapa dela): sempre por branch e PR, com o trabalho dividido em vários commits pequenos.
  - Um commit por mudança lógica, na ordem em que as peças dependem umas das outras. Arquivo que cresce aos poucos (traduções, configuração, layout) entra em partes, junto do que precisa dele. Não divida a ponto de criar commit quebrado ou sem sentido próprio.
  - Antes de commitar, mostre a lista de commits com as mensagens, e faça a pergunta única do fluxo junto com ela.
  - Verifique cada commit (tipos, lint e testes que se aplicam) e confira que o resultado final é idêntico ao que foi testado.
  - O PR referencia a issue: `Closes #12` se ela fica resolvida, `Refs #12` se sobra etapa.
  - Faça o merge com merge commit, nunca squash, para manter os commits na `main`. Depois, marque na issue os itens concluídos.
- Faça uma única pergunta para o fluxo inteiro, depois de deixar a mudança pronta e testada. Diga o que vai acontecer, por exemplo: "Posso fazer o commit, o push, abrir o PR e fazer o merge?". Um sim cobre todos os passos que a pergunta listou, e você os executa em sequência, sem perguntar de novo a cada passo.
- Se o usuário pedir só um passo ("faça o commit", "só o commit"), faça só esse passo e pare. O sim vale só para o que ele pediu.
- Pare e pergunte de novo se algo fugir do que a pergunta descreveu: testes ou CI falhando, conflito, mudança que não estava no commit, ou um merge que precise de algo além do combinado.

## Issues

- Sempre que encontrar um problema a ser resolvido (bug, pendência, limitação, tarefa que ficou de fora), registre uma issue no GitHub com `gh issue create`, com título claro, descrição com contexto e passos, e labels adequadas.
- Labels de referência: `bug`, `enhancement`, `documentation`, `question`, `vision`, `fsm`, `input`, `capture`, `security`, `good first issue`, `help wanted`.
- Se uma label não existir no repositório, crie-a com `gh label create` antes de usar.
- Antes de criar, procure duplicadas com `gh issue list --search`.
- Não registre issue para algo que você resolve na hora, na mesma tarefa.
