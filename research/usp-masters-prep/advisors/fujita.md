# André Fujita
- Instituição / Departamento: IME-USP (departamento de Ciência da Computação/Estatística: não verificado; OpenAlex lista também Kyushu University como afiliação)
- Laboratório: Group of Systems Biology and Systems Neuroscience, IME-USP (https://users.ime.usp.br/~fujita/index.html)
- Links: Lattes (página de CV do lab, não aberta): https://www.ime.usp.br/~fujita/cv.html | Scholar: https://scholar.google.com/citations?user=R2gGcVYAAAAJ (acessado via fetch automatizado: 201 entradas, 3.588 citações, h-index 33; ver análise abaixo) | OpenAlex: https://openalex.org/A5067767544 | ORCID: https://orcid.org/0000-0002-7756-7051

## Linha de pesquisa
Conectividade em sistemas biológicos via dependência estatística e causalidade de Granger, para modelar redes regulatórias gênicas e redes cerebrais funcionais e sua alteração em doenças; e estatística em grafos (teoria e métodos para comparar grafos, densidade espectral, seleção de modelos). Aplicações em dados genômicos/transcriptômicos/proteômicos e fMRI/EEG (fonte: página do laboratório).

## Papers principais
Fonte: OpenAlex (A5067767544), ordenado por citações; títulos conferidos. Um artigo de 2024 de finanças/coorte aparece como recente mas é periférico.

| Ano | Título | Periódico | Resumo/tópicos | Link |
|---|---|---|---|---|
| 2006 | Evaluating different methods of microarray data normalization | BMC Bioinformatics | Comparação de normalizações | https://doi.org/10.1186/1471-2105-7-469 |
| 2007 | Modeling gene expression regulatory networks with the sparse vector autoregressive model | BMC Systems Biology | GRN por VAR esparso, causalidade de Granger | https://doi.org/10.1186/1752-0509-1-39 |
| 2007 | Time-varying modeling of gene expression regulatory networks using the wavelet dynamic vector autoregressive method | Bioinformatics | GRNs variantes no tempo | https://doi.org/10.1093/bioinformatics/btm151 |
| 2009 | Recursive regularization for inferring gene networks from time-course gene expression profiles | BMC Systems Biology | Inferência de GRN regularizada | https://doi.org/10.1186/1752-0509-3-41 |
| 2012 | Discriminating Different Classes of Biological Networks by Analyzing the Graphs Spectra Distribution | PLoS ONE | Densidade espectral de grafos | https://doi.org/10.1371/journal.pone.0049949 |
| 2013 | A comparative study of statistical methods used to identify dependencies between gene expression signals | Briefings in Bioinformatics | Dependência/associação em expressão | https://doi.org/10.1093/bib/bbt051 |
| 2010 | Analyzing the connectivity between regions of interest: cluster Granger causality for fMRI | NeuroImage | Granger em fMRI | https://doi.org/10.1016/j.neuroimage.2010.05.022 |
| 2023 | Spectral density-based clustering algorithms for complex networks | Frontiers in Neuroscience | Clusterização espectral de redes | https://doi.org/10.3389/fnins.2023.926321 |

## Análise do Google Scholar (201 entradas)
Fonte: perfil do Scholar via fetch automatizado. Baseada só em títulos, autores e periódicos; abstracts não lidos. Acentos se perderam na captura e a contagem (201) vem da paginação, não de conferência linha a linha. Há duplicatas (preprint + periódico).

**Resultado principal:** nenhuma das 201 entradas menciona célula única, scRNA/scATAC-seq, foundation models ou Perturb-seq. A relação com a minha linha é metodológica (inferência causal de GRN e estatística para comparar redes), não de dados.

| Tema | Paper (ano, citações) | Relevância |
|---|---|---|
| Inferência de GRN | Modeling gene expression regulatory networks with the sparse vector autoregressive model (2007, 215) | Mais citado dele em GRN |
| | Time-varying modeling of GRNs using the wavelet dynamic VAR (2007, 100) | GRN variante no tempo |
| | Modeling nonlinear GRNs from time series (2008) e Estimation of nonlinear GRNs via L1 regularized NVAR (2008) | GRN não linear |
| | Identifying regulational alterations in GRNs by state space representation of VAR models... (BMC Genomics 2012) | Mudança de regulação entre condições |
| | Granger causality in systems biology (2010, 38); Identification of Granger causality between gene sets (2010) | Base teórica |
| | The impact of measurement errors in the identification of regulatory networks (BMC Bioinformatics 2009) | Ruído de medição |
| Causalidade genótipo-fenótipo | Causal inference and structure learning of genotype-phenotype networks using genetic variation (2016, capítulo); A Comparative Study of Algorithms for Learning Causal Genotype-Phenotype Networks (Ribeiro, Soler, Fujita; ano não exibido) | Estrutura causal em biologia |
| Comparar redes | BioNetStat (Front Genet 2019, 43); CoGA (PLoS One 2015, 27); A semi-parametric statistical test to compare complex networks (J Complex Networks 2020); Spectrum-based statistical methods for directed graphs with applications in biological data (2023) | Testes para dizer se duas redes diferem |
| Dependência gene-gene | A comparative study of statistical methods used to identify dependencies between gene expression signals (Brief Bioinform, 198) | Medidas de associação |
| Epigenética (colaborador) | Genome-wide promoter methylation profiling... melanoma progression (Clin Epigenetics 2022); Gene expression and promoter methylation of angiogenic... factors in melanoma (Mol Oncol 2019) | Metilação em bulk, não ATAC |
| Deep learning/causal (fora da biologia) | Causality-inspired models for financial time series forecasting (2024); Macro-aware time series forecasting via hierarchical mixed-frequency attention (2026) | Atenção e causalidade, mas em finanças |

### Foco dos últimos 5 anos (2021 a 2026), por ML e biologia
Baseado só nos títulos das ~60 entradas do período no Scholar (com duplicatas); classificação e contagens aproximadas, minhas. Em trabalhos colaborativos nem sempre se sabe o papel dele.

**Mais ativo (volume e continuidade até 2026):**
1. Estatística de grafos: densidade espectral, hipergrafos, grafos dirigidos, pacote StatGraph (coautores recorrentes: Guzman, Stadler).
2. ML em séries temporais financeiras (2024 a 2026, com Oliveira e Cucuringu): modelos inspirados em causalidade, atenção hierárquica, robustez de vieses indutivos.
3. Neurociência, fisiologia e coortes de saúde: conectividade cerebral, variabilidade da frequência cardíaca, choque séptico, coorte Germina.
4. Oncologia clínica: sobrevida e estratificação em câncer de pulmão.
5. Biologia molecular, em menor volume: redes de co-expressão no envelhecimento, metilação em melanoma (colaborador), DNA data storage.

| | O que ele faz |
|---|---|
| **ML e estatística** | Estatística espectral de grafos e testes entre redes; previsão financeira com atenção e viés causal; modelos supervisionados de sobrevida e de estados cognitivos; clusterização por mistura com covariáveis; análise discriminante funcional |
| **Biologia** | Transcriptoma de envelhecimento em tecidos humanos; câncer (pulmão, melanoma); cérebro e autismo; fisiologia do choque séptico; desenvolvimento infantil e microbioma (Germina) |

**Como usa os dois:** a ponte é quase sempre rede como objeto estatístico, não deep learning.
- Expressão e redes: *A combination of differential expression and network connectivity analyses identifies... RNA splicing and processing genes altered with age* (Aging, 2025; bioRxiv 2023).
- Conectividade cerebral: *Granger causality among graphs...* (Entropy, 2021) e clusterização espectral de redes cerebrais (Front Neurosci, 2023).
- Câncer: clusterização com covariáveis para estratificação (2023) e modelos de sobrevida.

**Para a minha pesquisa:** nenhum trabalho de GRN de célula única, scATAC, foundation models biológicos ou Perturb-seq nesses 5 anos. Ele publica deep learning com viés causal, mas em finanças (*Causality-inspired models for financial time series forecasting*, 2024; *On the role of inductive biases in financial time series forecasting robustness*, 2026); robustez sob mudança de regime é parente de OOD, ponto de partida possível para a conversa (ou sinal de que o interesse em ML dele está fora da biologia).

**Direção recente:** o trabalho em GRN biológica concentra-se em 2007-2014, com BioNetStat (2019) e comparação de redes (2020, 2023) depois disso. De 2023 a 2026 predominam teoria espectral de grafos e hipergrafos, previsão financeira e coortes de saúde (Germina). Isso sugere que o interesse atual dele não está em GRN de célula única, ponto a esclarecer numa conversa.

## Relação com meu mestrado (virtual cell)
**Afinidade: Média** — fortíssimo em causalidade (Granger), inferência de GRNs e estatística para comparar redes, tudo computacional; porém dados são microarray/bulk/fMRI, sem single-cell, ATAC, deep learning biológico ou Perturb-seq (confirmado pelos títulos das 201 entradas do Scholar, não por abstracts). Ponte possível (ideia minha, não publicada por ele): avaliar se previsões de knockout de modelos fundacionais (com/sem contexto de ATAC) recuperam a estrutura causal da GRN, usando os testes de comparação de redes dele (BioNetStat, teste semi-paramétrico) e densidade espectral como métrica de similaridade.

## Fontes e lacunas
- Verificado: laboratório e linhas (página do lab); publicações (Google Scholar, 201 entradas, só títulos; OpenAlex para a tabela anterior).
- Não verificado: Lattes, departamento exato, vínculo ativo no programa, abstracts, trabalhos recentes em single-cell. Nome confere com IME-USP.

## Rascunho de e-mail (proposta multimodal de diagnóstico)

> **Assunto:** Mestrado em Bioinformática (USP) — Sinal biológico vs. confundidores em modelos multimodais de detecção precoce de câncer
>
> Prezado Prof. André Fujita,
>
> Meu nome é Leandro Kinoshita. Sou bacharel em Ciência da Computação, com experiência em engenharia de software e ciência de dados, e estou me preparando para ingressar no Programa Interunidades em Bioinformática da USP (2027). Escrevo para saber se o senhor terá disponibilidade para orientar novos alunos de mestrado neste ciclo.
>
> Acompanho seu trabalho em rigor estatístico, inferência causal em sistemas biológicos e, mais recentemente, robustez e vieses indutivos causais em modelos de *deep learning*. Meu interesse no mestrado é investigar **se modelos multimodais de detecção precoce de câncer em sangue (cfDNA) realmente aprendem biologia tumoral ou se apoiam em atalhos de lote, centro e idade**. A ideia é estruturar o problema em duas frentes complementares: (1) simulações controladas com sinal tumoral plantado e efeito de lote invertido no teste, para calibrar limites de detecção e métodos de auditoria; e (2) testes de intervenção causal em representações internas (além de simples decodificação) em coortes públicas retidas, sempre comparando com *baselines* estatísticos fortes.
>
> Notei que parte importante das suas publicações recentes está em estatística de grafos e séries temporais; gostaria muito de ouvir se esse recorte em rigor estatístico e causalidade aplicada a dados biomédicos faz sentido para o seu grupo hoje.
>
> Teria 20 minutos para uma conversa, presencial no IME ou online? Seguem meu [CV/Lattes] e [GitHub].
>
> Muito obrigado pela atenção,
> Leandro Kinoshita


## Rascunho de e-mail

> **Assunto:** Mestrado em Bioinformática (USP): inferência causal de redes regulatórias e modelos fundacionais
>
> Prezado Prof. André Fujita,
>
> Meu nome é Leandro [sobrenome]. Sou bacharel em Ciência da Computação, com experiência em engenharia de software e ciência de dados, e participo do processo seletivo do Programa Interunidades em Bioinformática da USP (1º semestre de 2027). Escrevo para saber se o senhor tem interesse e disponibilidade para orientar novos alunos de mestrado neste ciclo.
>
> Meu interesse é em modelos de célula virtual que prevejam o efeito de perturbações. Li seu trabalho de inferência de redes regulatórias com VAR esparso (BMC Systems Biology, 2007) e seus testes estatísticos para comparar redes (por exemplo, BioNetStat, 2019). A pergunta que gostaria de explorar é: em simulações com GRN conhecida, modelos amortizados de inferência causal e modelos fundacionais recuperam a estrutura regulatória sob mudança de distribuição melhor do que métodos como VAR/Granger? A ideia é comparar com baselines estatísticos fortes, e um resultado nulo também seria informativo.
>
> Notei que suas publicações mais recentes se concentram em estatística de grafos. Gostaria de ouvir se esse recorte em biologia ainda faz sentido para o seu grupo.
>
> Teria 20 minutos para uma conversa, presencial ou online? Seguem meu [CV/Lattes] e [GitHub].
>
> Atenciosamente,
> Leandro [sobrenome]

## Contato (rascunho de e-mail, versão anterior)
- Professor André Fujita
- Lab: https://users.ime.usp.br/~fujita/index.html
- Google Scholar: https://scholar.google.com/citations?user=R2gGcVYAAAAJ

### 1. Como alinhar seu tema ao perfil de pesquisa do Prof. André Fujita

Pelo histórico de publicações e perfil no IME-USP, a base forte do trabalho do André Fujita envolve:

* **Estatística em redes / complex networks:** densidade espectral de grafos, testes estatísticos não-paramétricos e semi-paramétricos para comparar redes, estruturas dirigidas e modelos de grafos.
* **Inferência causal e dinâmica de sistemas:** causalidade de Granger, modelos autorregressivos esparsos/dinâmicos e inferência de redes regulatórias / conectividade a partir de dados biológicos e de neuroimagem.
* **Estatística computacional, machine learning e biologia de sistemas:** análise de dados de expressão gênica, transcriptômica, redes biológicas e modelagem de sistemas complexos.

**Onde entra o seu interesse (*Virtual Cells* e *causal foundation models*):**

* Em vez de apresentar *Virtual Cells* apenas como um grande modelo preditivo genérico, mostre como **causalidade, dinâmica temporal/perturbação e estrutura de redes** dialogam com a investigação de sistemas celulares e *foundation models* biológicos (por exemplo: inferência de relações causais sob perturbação, representação estrutural/espectral de redes celulares ou avaliação rigorosa de causalidade vs. correlação em modelos de larga escala).
* Deixe claro que o recorte exato do projeto pode ser refinado em conversa com ele — isso mostra maturidade científica e abertura para a orientação, em vez de chegar com um escopo rígido demais.

---

### 2. Boas práticas no primeiro contato por e-mail

* **Assunto direto e informativo:** inclua a palavra *Mestrado*, o programa (*Bioinformática USP*) e o eixo temático.
* **Tamanho curto e escaneável:** professores recebem muitas mensagens. Em 3 a 4 parágrafos curtos, responda: quem é você, por que o trabalho dele importa para o seu objetivo, qual ideia/pergunta inicial você quer investigar e o que você está pedindo (uma conversa rápida / alinhamento sobre orientação no mestrado).
* **Referência concreta às publicações:** cite 1 ou 2 linhas ou artigos do perfil dele (como inferência causal/redes dinâmicas ou métodos estatísticos em grafos) e explique como isso se conecta ao que você quer construir em *Virtual Cells* / *causal foundation models*.
* **Anexos essenciais (e leves):** CV resumido ou link para CV/Lattes, GitHub/projetos relevantes e, se fizer sentido no momento do processo seletivo, um breve resumo de 1 página com ideias iniciais de pesquisa (sem tratar como projeto fechado antes da conversa).
* **Atenção ao calendário acadêmico:** em meados de dezembro, muitas atividades universitárias entram em ritmo de férias/encerramento de semestre, então vale enviar agora de forma objetiva e manter paciência caso o retorno ocorra entre o fim do ano e o início do próximo período letivo.

---

### 3. Modelo de e-mail (em português)

> **Assunto:** Interesse em orientação de Mestrado (Bioinformática USP) — Virtual Cells e Causalidade
> Prezado Prof. André Fujita, bom dia / boa tarde.
> Meu nome é Leandro, sou bacharel em Ciência da Computação com atuação em engenharia de software e ciência de dados, e estou me preparando para ingressar no Programa Interunidades de Pós-Graduação em Bioinformática da USP.
> Acompanho seu trabalho em estatística de redes, modelagem de sistemas complexos e inferência causal — especialmente a forma como métodos estatísticos rigorosos são usados para investigar estrutura de redes e relações causais em dados biológicos. Meu objetivo no mestrado é pesquisar **Virtual Cells**, explorando como **causal foundation models** podem ajudar a modelar mecanismos e respostas a perturbações em vez de apenas capturar correlações observacionais.
> Gostaria muito de saber se você terá disponibilidade para orientar novos alunos de mestrado no próximo ciclo e, se possível, agendar uma breve conversa (presencial no IME ou online) para ouvir sua visão sobre como esse tema se conecta às suas linhas de pesquisa atuais.
> Seguem meu [CV / Lattes] e meu [GitHub / página], além de um breve rascunho de ideias de pesquisa caso seja útil.
> Agradeço pela atenção e pelo tempo.
> Atenciosamente,
