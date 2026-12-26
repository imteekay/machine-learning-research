# Ronaldo Fumio Hashimoto
- Instituição / Departamento: IME-USP, Departamento de Ciência da Computação. Professor Associado, no IME desde 1990 (fonte: página pessoal, atualizada em dez/2026)
- Credenciamento: orientador do Programa Interunidades em Bioinformática e do PPG em Ciência da Computação do IME (fonte: página pessoal)
- Laboratório: sem nome formal; a página usa "Research group". Alunos atuais: 4 de doutorado (3 em Bioinformática, 1 em Computação) e 2 de mestrado em Bioinformática
- Links: [página pessoal](https://users.ime.usp.br/~ronaldo/) | [Lattes](https://buscatextual.cnpq.br/buscatextual/visualizacv.do?id=K4723135Z6) | [Google Scholar](https://scholar.google.com/citations?user=SBu22bUAAAAJ&hl=pt-BR) | [ORCID](https://orcid.org/0000-0002-6399-8790) | [Scopus](https://www.scopus.com/authid/detail.uri?authorId=7101747416) | [Repositório USP](https://repositorio.usp.br/result.php?codpes=63092) | OpenAlex: https://openalex.org/A5001183500
- Formação: Bacharel em Física (USP); mestrado (1994) e doutorado (2000) em Matemática Aplicada (IME-USP); pós-doc na Texas A&M (2001 a 2003) com Edward R. Dougherty, financiado pelo NHGRI/NIH; livre-docência IME-USP (2010)
- Cargos: Diretor do IME-USP (2025 a 2026) e vice-diretor (2022 a 2025); bolsista de produtividade CNPq nível C (2025 a 2028); editor de Scientific Reports desde 2023

## Linha de pesquisa
A página descreve duas linhas: (1) "bioinformática e biologia de sistemas aplicadas à saúde (oncologia, malária e virologia)" e (2) morfologia matemática (árvores de componentes, operadores conexos) combinada com deep learning. A segunda não tem relação com o seu mestrado.

Dentro da primeira:
- **Redes regulatórias gênicas:** inferência e dinâmica de redes Booleanas, Booleanas com limiar e Booleanas probabilísticas; seleção de genes pelo coeficiente de determinação (CoD); genes IMP (intrinsecamente preditivos multivariados); análise de espaço neutro. Vem da escola do Dougherty.
- **Oncologia de sistemas:** modelos Booleanos de decisão de destino celular (apoptose, ferroptose, piroptose, resistência a drogas) envolvendo p53 e RNAs não codificantes; métodos de IA para oncologia de precisão.
- **Malária:** redes de coexpressão e sinalização em *Plasmodium falciparum* (proteassoma, IP3, cálcio).
- **Virologia:** aprendizado de máquina em genomas virais; vacinologia reversa computacional para influenza aviária (H5N1).

Projetos listados na página pessoal (anos só quando informados):
- INCT-OPTIT, Oncologia de Precisão (CNPq/FAPESP): co-coordena o Módulo 5, métodos de IA para diagnóstico e predição.
- "Deep learning and graphs for predicting interactions among targets of cancer-related cellular pathways (deephash)": projeto de HPC no Santos Dumont (LNCC), desde 2022, coordenador.
- FAPESP Temático 23/07656-0 (2025 a 2030), sinalização Plasmodium-hospedeiro, liderado por Célia R. S. Garcia.
- FAPESP 25/26670-0, vacinologia reversa e influenza aviária (lidera o pilar computacional).
- FAPESP 25/07028-5, CCD IAMAI (2025 a 2030), liderado por Roberto M. Cesar Jr. O papel dele no projeto está ambíguo na página.
- TRANSCEND, CAPES-COFECUB Brasil-França (2026 a 2029), membro.

## Papers principais
Inventário inicial baseado na página pessoal e no OpenAlex. Para os trabalhos de oncologia e modelos híbridos verificados em fontes primárias, ver os resumos abaixo.

| Ano | Título | Periódico | Tópicos | Link |
|---|---|---|---|---|
| 2003 | Steady-state analysis of genetic regulatory networks modelled by probabilistic Boolean networks | Comp. and Functional Genomics | Estado estacionário de GRNs em PBNs | https://doi.org/10.1002/cfg.342 |
| 2004 | Growing genetic regulatory networks from seed genes | Bioinformatics | Construção incremental de GRNs | https://doi.org/10.1093/bioinformatics/bth074 |
| 2004 | Is cross-validation better than resubstitution for ranking genes? | Bioinformatics | Seleção de genes, erro de estimação | https://doi.org/10.1093/bioinformatics/btg399 |
| 2022 | Dynamical modeling of miR-34a, miR-449a, and miR-16 reveals numerous DDR signaling pathways regulating senescence, autophagy, and apoptosis in HeLa cells | Scientific Reports | Modelo Booleano de resposta a dano ao DNA | https://doi.org/10.1038/s41598-022-08900-y |
| 2023 | Quadra-stable dynamics of p53 and PTEN in the DNA damage response | Cells | Dinâmica p53/PTEN | não verificado |
| 2023 | Boolean model of the oncogene role of FAM111B in lung adenocarcinoma | Comput. Biol. Chem. | Boolean, câncer de pulmão | https://www.sciencedirect.com/science/article/abs/pii/S1476927123001172 |
| 2024 | LncRNA PTENP1/miR-21/PTEN axis modulates EMT and drug resistance in cancer: dynamic Boolean modeling for cell fates in DNA damage response | Int. J. Mol. Sci. | Boolean, resistência a drogas | https://doi.org/10.3390/ijms25158264 |
| 2025 | DNA damage-induced ferroptosis: a Boolean model regulating p53 and non-coding RNAs in drug resistance | Proteomes | Boolean, ferroptose | https://doi.org/10.3390/proteomes13010006 |
| 2025 | Targeting NSCLC drug resistance: systems biology insights into the MALAT1/miR-145-5p axis and Wip1 in regulating ferroptosis and apoptosis | J. R. Soc. Interface | Biologia de sistemas, GRN | https://doi.org/10.1098/rsif.2024.0852 |
| 2025 | Gene network analysis of Plasmodium falciparum ubiquitin-proteasomal system pathways reveals co-expression of the E1, E2 and E3 enzymes | Heliyon | Coexpressão, malária | não verificado |

## Pesquisa verificada: deep learning e oncologia de precisão

Os quatro eixos abaixo têm alvos diferentes: **prever uma ligação molecular, prever um desfecho clínico, prever uma trajetória de sinalização ou simular um destino celular**. Um bom resultado em um deles não valida os demais. Para cada recurso, a nota distingue o que está publicado, o que foi proposto e o que é uma ideia para o mestrado.

### 1. DeepHash — grafos e interações em vias de câncer

- **Registro do projeto — [página pessoal](https://users.ime.usp.br/~ronaldo/), [IME/Lattes](https://lattes.ime.usp.br/ime/membro-9283304583756076.html) e [UFABC](https://cientometria.pesquisa.ufabc.edu.br/PPGs-UFABC/PPG-ciencia-da-computacao/membro-1228255861618623.html).** Hashimoto é o coordenador do projeto no Santos Dumont/LNCC, listado desde 2022. O objetivo é usar grafos, deep learning e expressão gênica para priorizar interações proteína–proteína em vias oncológicas. A frente proteína–ligante prevê triagem virtual, reclassificação por redes neurais e avaliação computacional por dinâmica molecular. São objetivos, não resultados experimentais confirmados. Não localizei artigo, código ou benchmark que pudesse atribuir ao projeto com segurança.
- **Swarnkar et al. (2015), [*Identifying dense subgraphs in protein–protein interaction network for gene selection from microarray data*](https://doi.org/10.1007/s13721-015-0104-3) — coautoria de Hashimoto; resumo.** Combina microarrays com subgrafos densos de uma rede de interações proteína–proteína para selecionar genes e identificar nós centrais que a expressão diferencial sozinha pode perder. Avalia câncer de próstata, leucemia linfocítica crônica e doença pulmonar intersticial. É um precedente para integrar expressão e estrutura de rede, não usa deep learning e não prevê novas interações.
- **Feng et al. (2020), [*Signaling interaction link prediction using deep graph neural networks integrating protein-protein interactions and omics data*](https://doi.org/10.1101/2020.12.23.424230) — preprint externo; métodos e resultados.** O deepSignalingLinkNet integra a topologia do STRING com expressão e número de cópias de 13 tipos de câncer do TCGA. Aprende a recuperar ligações de vias curadas no KEGG e reporta ganho ao combinar topologia e ômicas. A avaliação usa ligações conhecidas e pares sem anotação como negativos; ausência de anotação não é prova de ausência de interação. Recuperar uma ligação curada não demonstra que ela é causal nem que o modelo prevê a resposta a uma intervenção. Não é uma publicação do DeepHash.

### 2. INCT-OPTIT — IA para desfechos clínicos

- **INCT-OPTIT, [FAPESP 25/27077-0](https://bv.fapesp.br/pt/auxilios/119993/instituto-nacional-de-ciencia-e-tecnologia-em-oncologia-de-precisao-para-tratamento-do-idoso-tabagis/) — projeto, não paper.** Coordenado por Luiz Paulo Kowalski, com sede no ICESP, o instituto foca idosos tabagistas, com atenção a tumores de cabeça e pescoço e pulmão. O Módulo 5 prevê integrar dados para diagnóstico, acompanhamento e predição de desfechos. A FAPESP lista Hashimoto como pesquisador associado; sua página pessoal informa que ele co-coordena o módulo. O registro não documenta uma arquitetura de deep learning específica nem um modelo pronto.
- **[FAPESP 26/20129-8](https://bv.fapesp.br/pt/bolsas/250367/desenvolvimento-e-validacao-interna-de-modelo-preditivo-de-desfechos-cirurgicos-em-pacientes-idosos-/) — projeto vinculado, sob responsabilidade de Fabio Albuquerque Marchi.** Planeja desenvolver e validar internamente um modelo retrospectivo para eventos adversos até 30 dias após cirurgia de câncer de cabeça e pescoço em idosos, usando dados disponíveis antes e durante a operação. O alvo é um desfecho clínico composto; não é uma medida de resposta molecular. O registro não é um resultado nem confirma autoria de Hashimoto.
- **[*Machine Learning Predicts 30-Day Readmission and Mortality After Surgical Resection of Head and Neck Cancer* (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11924807/) — artigo externo; métodos e resultados.** Treina modelos sobre um registro dos EUA com 103.891 pacientes. No teste aleatório interno, o ensemble reporta AUROC de 0,80 para mortalidade e cerca de 0,66–0,67 para reinternação; a análise com divisão temporal reporta máximos de 0,75 e 0,64, respectivamente. Isso ilustra por que testar fora da divisão aleatória importa. Não é uma validação no ICESP, não é uma coorte dedicada apenas a idosos tabagistas e não mede efeito causal do tratamento.
- **[*Outcome Prediction in Older Adults With Head and Neck Cancer Undergoing Chemoradiation* (2025)](https://doi.org/10.1001/jamaoto.2025.3840) — artigo externo; resumo.** Duas redes neurais usam dados clínicos retrospectivos para estratificar sobrevida global e sobrevida livre de progressão em pessoas com 65 anos ou mais tratadas com quimiorradioterapia. Na validação externa, as AUROCs foram 0,68 e 0,64, respectivamente. É um exemplo de validação de prognóstico em idosos, não de complicação cirúrgica ou seleção causal de tratamento.

### 3. Modelos híbridos — dinâmica de sinalização em câncer de mama

- **Sousa et al. (2023), [*Exploring Identifiability in Hybrid Models of Cell Signaling Pathways*](https://doi.org/10.1007/978-3-031-42715-2_14) — artigo de conferência, com Hashimoto como coautor.** Uma equação diferencial universal (UDE) combina um submodelo mecanístico de 12 reações com uma rede neural que estima contribuições ausentes. As séries são simuladas pela rede completa, com 38 espécies químicas e 51 reações. Os resultados iniciais indicam que o termo aprendido recupera parte da contribuição omitida. Como a referência é conhecida no simulador, é possível medir erro do componente e erro da trajetória separadamente. Isso não prova que cada interação ou parâmetro seja identificável de forma única em dados reais.
- **Sousa (2025), [*Exploring Hybrid Modeling of Cell Signaling Pathways*](https://repositorio.usp.br/item/003290114) — tese orientada por Marcelo da Silva Reis e coorientada por Hashimoto; capítulos 4–5 do [texto integral](https://doi.org/10.11606/t.95.2025.tde-10022026-122908).** Amplia a avaliação para simuladores e dados reais. No estudo de mama, usa citometria de massa de AU565 para combinar um núcleo Raf–MEK–ERK com correções neurais. Cada ponto temporal é a mediana de uma população diferente, não o acompanhamento das mesmas células. A Tabela 5.3 retém duas séries do mesmo tratamento por teste: SMAPE de 1,56% nas duas séries de iPKC e de 8,73% e 7,40% nas séries de iMEK. São resultados de predição dentro de uma linhagem. Não demonstram que o termo aprendido representa um mecanismo molecular único, nem transferência entre doadores ou linhagens.
- **Tognetti et al. (2021), [*Deciphering the signaling network of breast cancer improves drug sensitivity prediction*](https://doi.org/10.1016/j.cels.2021.04.002) — artigo externo e fonte dos [dados de sinalização](https://doi.org/10.17632/gvh2vtg86r.1); métodos e resultados.** Mede sinalização por citometria de massa em 62 linhagens de câncer de mama e cinco de tecido saudável, com séries temporais após estímulo e perturbações. Em validação com linhagens retidas, preditores derivados dos modelos de sinalização foram úteis para alguns grupos de drogas, em particular PI3K–mTOR; o RNA previu sensibilidade para um número maior de drogas no painel como um todo. O alvo do artigo é sensibilidade medida por IC50; o da tese é a trajetória de um marcador. O dataset permite investigar se a transferência entre linhagens se mantém sem trocar esses desfechos.

### 4. Redes Booleanas — destino celular e resistência em câncer

- **Gupta et al. (2025), [*Targeting NSCLC drug resistance*](https://doi.org/10.1098/rsif.2024.0852) — coautoria de Hashimoto; métodos, resultados e [suplemento](https://doi.org/10.6084/m9.figshare.29126148.v1).** A rede usa regras Booleanas curadas da literatura e atualização estocástica para simular ferroptose, apoptose, senescência e resistência no câncer de pulmão de não pequenas células. Os autores comparam comportamentos do modelo com observações experimentais independentes. O suplemento marca três circuitos de feedback como previsões sem suporte experimental direto. É uma boa referência para separar o que o modelo reproduz do que ele apenas sugere.
- **Gupta, Silveira e Hashimoto (2023), [*A Boolean model of the oncogene role of FAM111B in lung adenocarcinoma*](https://www.sciencedirect.com/science/article/abs/pii/S1476927123001172) — resumo.** O modelo liga p53 e FAM111B a dois destinos no checkpoint G2/M: parada do ciclo e apoptose. O resumo relata concordância parcial com dados de ganho e perda de função e propõe um circuito p53/FAM111B/BAG3. O circuito é hipótese do modelo, não uma aresta identificada de novo em dados de célula única.
- **Gupta et al. (2024), [*LncRNA PTENP1/miR-21/PTEN Axis Modulates EMT and Drug Resistance in Cancer*](https://doi.org/10.3390/ijms25158264) — coautoria de Hashimoto; métodos e resultados.** Integra literatura de mama, carcinoma hepatocelular e carcinoma escamoso oral em uma rede para estudar transição epitélio-mesenquimal, resistência e destinos após dano ao DNA. As frequências de destino são de simulações Monte Carlo; não estimam a probabilidade do efeito em um paciente. O trabalho ajuda a formular hipóteses sobre quais comportamentos deveriam ser compartilhados entre contextos, mas não testa generalização para um tumor retido.
- **Gupta et al. (2025), [*DNA Damage-Induced Ferroptosis*](https://doi.org/10.3390/proteomes13010006) — coautoria de Hashimoto; métodos e resultados.** A rede distingue formas funcionais de p53 e integra RNAs não codificantes e regulação do transportador xCT para comparar senescência, apoptose e ferroptose. O artigo coteja alguns comportamentos com observações publicadas e gera hipóteses sobre circuitos de feedback. Essas previsões são condicionadas à estrutura e às regras da rede, não demonstram eficácia terapêutica.

## Relação com meu mestrado (virtual cell)

**Afinidade: média para a proposta atual; mais forte se o recorte central for modelagem híbrida de vias e generalização a perturbações.** A ponte mais sólida é a sequência **rede com mecanismo parcialmente conhecido → termo neural para a parte ausente → comparação de previsões em condições retidas**. DeepHash oferece uma segunda conexão, como fonte potencial de conhecimento prévio de vias, mas não há resultados públicos verificados que justifiquem adotá-lo como método. OPTIT é uma conexão clínica e institucional, não o mesmo problema da tese.

Como adaptar a [proposta causal](../../virtual-cell-research/00-plan/proposals/causal-research-proposal.md) sem confundir objetivos:

1. **E0 — tornar o controle sintético mecanístico.** Usar um simulador de sinalização ou uma rede Booleana como referência conhecida e comparar uma dinâmica completa com uma versão incompleta, como no trabalho de 2023. Medir separadamente previsão da resposta e recuperação da contribuição omitida. O resultado que mudaria minha conclusão: a rede neural melhora o erro de predição, mas não recupera o componente conhecido ou falha quando a correlação com lote se inverte.
2. **Piloto oncológico — reproduzir o alvo estreito da tese antes de ampliar a escala.** Usar as séries públicas de mama para prever a dinâmica de pERK em um tratamento retido, com mediana por tempo como alvo. Comparar UDE com ODE isolada, rede sem mecanismo e uma referência simples, com as mesmas entradas. Reportar erro por tratamento e comparar amplitude e tempo do pico da série, onde observáveis. Só depois testar em linhagem retida, com tratamentos em comum. Essa etapa complementa E2/E3; não substitui a previsão de expressão nem o teste em doadores de CD4+.
3. **E1/E3/E4 — testar se o conhecimento de via é o que ajuda.** Comparar o mesmo preditor com informação de via curada, sem ela e com uma referência estrutural embaralhada, mantendo entradas e capacidade comparáveis. Pedir ganho sobre a resposta média da mesma intervenção, redução do erro em unidades retidas e melhora em assinaturas biológicas pré-definidas. Se o ganho sobreviver ao embaralhamento ou só aparecer no escore global, não atribuí-lo à biologia da via. Mesmo um ganho robusto não demonstra identificação causal da rede.

**Pergunta para a conversa:** “Na tese do Sousa, o termo neural melhora a previsão de pERK. Que teste separaria uma correção que só melhora o ajuste de uma que recupera uma contribuição biológica ausente? Faria sentido começar com o simulador como referência e depois testar em linhagens de mama retidas?”

**Orientação:** vale conversar com Hashimoto sobre orientação ou coorientação no recorte mecanístico-oncológico. Para o desenho atual, ainda é preciso confirmar quem pode apoiar o processamento de scRNA-seq/Perturb-seq, a avaliação fora de contexto e a interpretação causal. As fontes verificadas não estabelecem que seu grupo trabalhe com foundation models ou transferência entre doadores. Disponibilidade para 2027 e acesso a projetos, dados ou infraestrutura são perguntas, não premissas.

## Google Scholar: 2021 a 2026, por domínio
Perfil: 161 entradas, 1.721 citações (597 desde 2021), h-index 21 (14 desde 2021). 42 entradas de 2021 em diante (2026: 8; 2025: 9; 2024: 7; 2023: 6; 2022: 11; 2021: 1). Descontando 3 duplicatas que o Scholar não uniu e 1 nota de jornal, restam cerca de 38 trabalhos distintos.

| Domínio | Nº | O que é | Relação com meu tema |
|---|---|---|---|
| **Redes Booleanas em câncer** | ~13 | Modelos Booleanos de p53/PTEN, lncRNA (MALAT1, GAS5, XIST, ANRIL, DLX6-AS1), miR-34a/145/16, ferroptose, apoptose, piroptose, resistência a drogas em pulmão, mama e estômago. Primeiro autor quase sempre S. Gupta, com D. A. Silveira e J. C. M. Mombach | Média: GRN dinâmico com knockout exato, mas curado da literatura, sem dado de célula única |
| **Modelos híbridos NN + ODE** | 2 | Artigo BSB (2023) em coautoria e tese de Sousa (2025) em coorientação | **Mais próximo do meu tema.** Recuperar uma contribuição omitida em um simulador é um teste de recuperação mecanística; prever uma trajetória real é outro teste e não estabelece identificabilidade causal |
| **Malária (Plasmodium)** | 4 | Redes de coexpressão de E1/E2/E3 (Heliyon 2025), vias de IP3, "Decoding ubiquitination..." (2023), indicador de cálcio GCaMP3. Com C. R. S. Garcia e L. H. Cano | Baixa: coexpressão em bulk, mas é a ponte de biologia experimental |
| **Virologia + ML** | 3 | Predição de hospedeiro do SARS-CoV-2, uso de códons com ML, redes complexas e entropia em sequências | Baixa: ML em sequência, sem perturbação |
| **Morfologia matemática e imagens** | ~13 | Árvores de componentes, transformadas de distância, filtros conexos treináveis em redes profundas ("A trainable connected filter preprocessing layer...", "Neural Disjunctive Normal Forms for Learning Exact Rank Filters", 2026) | Nenhuma como tema biológico. Interesse só como cultura: ele projeta camadas neurais com viés indutivo exato (lógica/morfologia), parente de arquiteturas com viés causal |
| Outros | 2 | Desambiguação lexical, classificadores de segmentos | Nenhuma |

**Limite do levantamento:** a classificação do Scholar foi feita inicialmente por títulos e conta a tese como uma entrada, não como artigo. A leitura da tese confirma uso de dados reais de sinalização medidos em célula única e agregados por tempo. Portanto, “não trabalha com dados de célula única” é amplo demais. Isso também não equivale a usar transcriptômica de célula única, Perturb-seq ou modelos fundacionais.

## Afinidade (tese de diagnóstico)
**Média.** O gancho é o Módulo 5 do INCT-OPTIT (IA para diagnóstico e predição), que ele co-coordena segundo a página pessoal, e o trabalho com modelos híbridos e identificabilidade (E2, E3). Limites: o INCT foca idosos tabagistas com câncer de cabeça e pescoço e pulmão, não há cfDNA nem trabalho com *foundation models* verificados, e a rede INCT como ponte para um parceiro clínico (FW1, Trilho 2) é só hipótese. Leitura de fontes públicas; interesse e disponibilidade não verificados.

## Fontes e lacunas
- Scholar lido em dez/2026 (2 páginas, 161 entradas). Acentos perdidos na leitura; alguns locais de publicação não aparecem. A lista de 2021 em diante veio do texto literal.
- Verificado (página pessoal, lida em dez/2026): cargo, credenciamento, linhas, projetos, 10 publicações recentes, alunos, links.
- Do OpenAlex: papers clássicos de 2003/2004 e de 2022 a 2025 com DOI.
- Verificação dirigida em dez/2026: página pessoal, espelho institucional do Lattes, FAPESP, registros USP, textos e suplementos indicados nos resumos. Onde só consultei o resumo ou um registro institucional, a nota indica esse limite.
- Não verificado: bibliografia completa, resultados públicos atribuíveis ao DeepHash ou ao Módulo 5 do INCT-OPTIT, vagas e condições de orientação para 2027.

## Rascunho de e-mail (tese de diagnóstico; derivar da mensagem-base do [README](README.md))

> **Assunto:** Mestrado em Bioinformática (USP) — IA interpretável para detecção precoce de câncer (cfDNA) e oncologia de precisão
>
> Prezado Prof. Ronaldo Hashimoto,
>
> Meu nome é Leandro Kinoshita. Sou bacharel em Ciência da Computação, com experiência em engenharia de software e ciência de dados, e estou me preparando para ingressar no Programa Interunidades em Bioinformática da USP (2027). Escrevo para saber se o senhor terá disponibilidade para orientar novos alunos de mestrado neste ciclo.
>
> Acompanho seu trabalho na interseção entre IA, biologia de sistemas e oncologia, especialmente o Módulo 5 do INCT-OPTIT (IA para diagnóstico e predição) e os trabalhos com modelos híbridos e identificabilidade em vias de sinalização. Meu interesse é testar, em detecção precoce de câncer a partir de DNA livre no sangue (cfDNA), se modelos multimodais agregam algo além de baselines clássicos e da fração tumoral em coortes retidas, e se o que eles usam é biologia tumoral ou atalhos de centro, lote e idade. O projeto começa por simulações com verdade conhecida e usa dados públicos, com avaliação entre coortes e interpretabilidade com intervenção, em vez de apenas decodificação.
>
> Um parceiro hospitalar seria um acelerador opcional, não uma premissa. Gostaria de saber se um projeto desse tipo caberia na agenda do seu grupo e, se houver sinergia, se a rede do INCT-OPTIT poderia indicar um parceiro clínico ou um revisor biológico.
>
> Teria 20 minutos para uma conversa, presencial no IME ou online? Seguem meu [CV/Lattes] e [GitHub].
>
> Muito obrigado pela atenção,
> Leandro Kinoshita
