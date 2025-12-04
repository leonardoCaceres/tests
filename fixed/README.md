# Controle de Câmera Veicular com Visão Computacional

Este repositório contém um protótipo desenvolvido para controle de uma Câmera veicular.

# Descrição do Projeto

Este projeto utiliza algumas técnicas de detecção de faces como o Haar Cascade e o ultra lite face detection para detecção de objetos. O script main.py é o ponto de entrada principal, onde é escolhido a tecnica de detecção e o tipo de processamento, sendo possível utilizar processamento em serial ou paralelo. O processamento define como será realizado o controle dos motores, em serial os motores são executados na thread main, o que reduz a quantidade de frames inferidos por segundo e a fluidez das imagens mostradas na tela, ja em paralelo são criados processos que controlam os motores em paralelo o que permite a thread main em fazer inferencia nas imagens capturadas pela camera e maior fluidez na visualização dos frames inferidos na tela. 

Estrutura do Projeto

    main.py: Script principal que define o metodo de detecção e processamento dos movimentos dos motores.


## Requisitos

Antes de executar o projeto, certifique-se de que você possui os seguintes requisitos instalados:

- **Python 3**: Certifique-se de que o Python 3 está instalado em seu sistema.
- **Bibliotecas Python**:
  - `opencv-python` (para processamento das imagens capturadas)
  - `math` (já incluída na biblioteca padrão do Python)
  - `RPI.GPIO` (para controle de GPIO em Raspberry Pi)
  - `time` (para calculo de desempenho e , já incluída na biblioteca padrão do Python)
  - `multiprocessing` (para processamento em paralelo)

## Instalação das Bibliotecas

Para instalar as bibliotecas necessárias, execute os seguintes comandos:

```bash
pip install -r requirement.txt
```

# Executando o Projeto

Para rodar o protótipo, utilize o seguinte comando no terminal:
```bash

python main.py [escolha]
```

- **Sendo as escolhas disponiveis sendo**:

  - parallel_haar_cascade

  - parallel_ultra_lite_face_detection

  - serial_haar_cascade