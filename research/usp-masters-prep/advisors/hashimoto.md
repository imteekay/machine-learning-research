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

Projetos ativos (fonte: página pessoal; anos só quando informados):
- INCT-OPTIT, Oncologia de Precisão (CNPq/FAPESP): co-coordena o Módulo 5, métodos de IA para diagnóstico e predição.
- "Deep learning and graphs for predicting interactions among targets of cancer-related cellular pathways (deephash)": projeto de HPC no Santos Dumont (LNCC), desde 2022, coordenador.
- FAPESP Temático 23/07656-0 (2025 a 2030), sinalização Plasmodium-hospedeiro, liderado por Célia R. S. Garcia.
- FAPESP 25/26670-0, vacinologia reversa e influenza aviária (lidera o pilar computacional).
- FAPESP 25/07028-5, CCD IAMAI (2025 a 2030), liderado por Roberto M. Cesar Jr. O papel dele no projeto está ambíguo na página.
- TRANSCEND, CAPES-COFECUB Brasil-França (2026 a 2029), membro.

## Papers principais
Fontes: página pessoal (lista "Selected recent publications", só 2023 a 2025) e OpenAlex (clássicos). Resumos inferidos dos títulos; não li os artigos.

| Ano | Título | Periódico | Tópicos | Link |
|---|---|---|---|---|
| 2003 | Steady-state analysis of genetic regulatory networks modelled by probabilistic Boolean networks | Comp. and Functional Genomics | Estado estacionário de GRNs em PBNs | https://doi.org/10.1002/cfg.342 |
| 2004 | Growing genetic regulatory networks from seed genes | Bioinformatics | Construção incremental de GRNs | https://doi.org/10.1093/bioinformatics/bth074 |
| 2004 | Is cross-validation better than resubstitution for ranking genes? | Bioinformatics | Seleção de genes, erro de estimação | https://doi.org/10.1093/bioinformatics/btg399 |
| 2022 | Dynamical modeling of miR-34a, miR-449a, and miR-16 reveals numerous DDR signaling pathways regulating senescence, autophagy, and apoptosis in HeLa cells | Scientific Reports | Modelo Booleano de resposta a dano ao DNA | https://doi.org/10.1038/s41598-022-08900-y |
| 2023 | Quadra-stable dynamics of p53 and PTEN in the DNA damage response | Cells | Dinâmica p53/PTEN | não verificado |
| 2023 | Boolean model of the oncogene role of FAM111B in lung adenocarcinoma | Comput. Biol. Chem. | Boolean, câncer de pulmão | não verificado |
| 2024 | LncRNA PTENP1/miR-21/PTEN axis modulates EMT and drug resistance in cancer: dynamic Boolean modeling for cell fates in DNA damage response | Int. J. Mol. Sci. | Boolean, resistência a drogas | https://doi.org/10.3390/ijms25158264 |
| 2025 | DNA damage-induced ferroptosis: a Boolean model regulating p53 and non-coding RNAs in drug resistance | Proteomes | Boolean, ferroptose | não verificado |
| 2025 | Targeting NSCLC drug resistance: systems biology insights into the MALAT1/miR-145-5p axis and Wip1 in regulating ferroptosis and apoptosis | J. R. Soc. Interface | Biologia de sistemas, GRN | https://doi.org/10.1098/rsif.2024.0852 |
| 2025 | Gene network analysis of Plasmodium falciparum ubiquitin-proteasomal system pathways reveals co-expression of the E1, E2 and E3 enzymes | Heliyon | Coexpressão, malária | não verificado |

## Relação com meu mestrado (virtual cell)
**Afinidade: Baixa a Média** (antes: Baixa; sobe porque a página pessoal mostra deep learning com grafos e IA em oncologia de precisão, que o OpenAlex não mostrava).

**O que casa:**
- GRN é o objeto central dele, com tradição de inferência e dinâmica (redes Booleanas/PBN). É o mesmo objeto do seu H3 (as arestas recuperadas prevêem knockouts retidos?).
- Modelos Booleanos permitem knockout *in silico* com resultado exato. Isso é um gerador natural de verdade causal para o degrau L1 do plano de mundos controlados (minha ideia, não dele).
- Tem projeto de deep learning + grafos para interações em vias de câncer (deephash), com acesso a HPC (Santos Dumont).
- Está no programa Interunidades e tem rede de biologia e medicina: Célia Garcia (parasitologia, ICB), INCT-OPTIT (oncologia de precisão). Isso responde à sua necessidade de colaboração forte em biologia/medicina.

**O que não casa (nada disso aparece na página):** single-cell, Perturb-seq, foundation models, inferência causal formal, multi-ômica, epigenética. Os modelos dele são mecanísticos, pequenos e curados da literatura, com uso mais de bulk. Ele não treina modelos em dados reais de perturbação em larga escala.

**Ponte possível (minha ideia, a confirmar com ele):** usar redes Booleanas/PBN, como as do eixo p53/DDR que ele já publica, como (a) gerador de mundos semi-sintéticos com intervenções exatas e (b) referência mecanística para checar se previsões de knockout de modelos fundacionais ou causais respeitam a lógica regulatória conhecida. Pergunta para ele: modelos amortizados/fundacionais recuperam a dinâmica de uma rede Booleana quando vistos por dados de células únicas simulados com ruído?

**Riscos para a escolha como orientador único:**
- É Diretor do IME até 2026 (a página informa 2025 a 2026); a carga administrativa pode afetar disponibilidade. Perguntar sobre 2027 em diante.
- Tem 6 alunos de pós-graduação listados; não sei se tem vaga. Perguntar.
- A linha dele é mais mecanística/Booleana que estatística causal; falta a ponte estatística que Fujita oferece, e falta single-cell, que Nakaya oferece.

**Posição no ranking:** abaixo de Fujita e Nakaya para essa tese. Pode ser coorientador ou colaborador para o lado mecanístico e oncológico, ou plano C.

## Fontes e lacunas
- Verificado (página pessoal, lida em dez/2026): cargo, credenciamento, linhas, projetos, 10 publicações recentes, alunos, links.
- Do OpenAlex: papers clássicos de 2003/2004 e de 2022 a 2025 com DOI.
- Não verificado: Lattes e Scholar (não abertos); lista completa de publicações; tópicos dos alunos; 2026; se a coorientação formal é permitida pelo programa.
- Não achei na página: single-cell, causal, foundation models, perturbation, multi-omics, epigenética.
- A página não deixa claro o papel dele no CCD IAMAI.
