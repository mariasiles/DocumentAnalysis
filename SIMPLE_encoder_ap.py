"""
====================================================================================
 VERSION SIMPLE Y DIDACTICA (para explicar) — NO optimizada, NO para producir numeros.
 El codigo real que se ejecuta es train_encoder_ap.py.
====================================================================================

 IDEA: un ENCODER convierte cada grafo (conjunto de nodos-personaje) en UN vector.
       Se entrena con SMOOTH-AP: que los grafos del MISMO libro queden ARRIBA
       en el ranking de similitud. Sin nodo-a-nodo, sin profesor. (~84% grupo)

 FLUJO:   grafo (nodos) --encoder--> vector
          vectores --comparar--> ¿mismo libro arriba?  --> corrige el encoder
====================================================================================
"""
import torch, torch.nn as nn

# ------------------------------------------------------------------------------------
# 1) EL ENCODER:  un grafo (varios nodos de 19200-d)  ->  UN solo vector
# ------------------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, dim_nodo=19200, dim_vector=512):
        super().__init__()
        self.proyeccion = nn.Linear(dim_nodo, dim_vector)   # comprime cada nodo 19200 -> 512
        self.atencion   = nn.Linear(dim_vector, 1)          # aprende un "peso" por nodo

    def forward(self, nodos):                 # nodos = [n_nodos, 19200]
        h = self.proyeccion(nodos)            # [n_nodos, 512]  cada nodo comprimido
        pesos = torch.softmax(self.atencion(h), dim=0)   # [n_nodos, 1]  importancia de cada nodo
        vector = (pesos * h).sum(dim=0)       # [512]  suma ponderada -> UN vector del grafo
        return vector / vector.norm()         # normalizado (para usar coseno)


# ------------------------------------------------------------------------------------
# 2) LA LOSS SMOOTH-AP:  premia que los del MISMO libro esten arriba
#    (version con bucles, facil de leer)
# ------------------------------------------------------------------------------------
def smooth_ap_loss(vectores, libros):
    # vectores = [M, 512] (un vector por grafo del batch)
    # libros   = [M]      (a que libro pertenece cada grafo)
    M = len(vectores)
    S = vectores @ vectores.T          # S[q][i] = coseno entre el grafo q y el i
    TAU = 0.01                         # "suavizado" (para poder derivar)

    total_ap = 0.0
    n_queries = 0
    for q in range(M):                 # cada grafo hace de "consulta"
        # positivos = grafos del MISMO libro que q (menos el propio q)
        positivos = [i for i in range(M) if libros[i] == libros[q] and i != q]
        if len(positivos) == 0:
            continue

        ap = 0.0
        for i in positivos:            # por cada positivo, medir cuan arriba esta
            por_encima_total = 0.0     # cuantos grafos puntuan mas que i
            por_encima_pos   = 0.0     # ...y cuantos de esos son positivos
            for j in range(M):
                if j == q or j == i:
                    continue
                # sigmoide ~1 si j puntua MAS que i (esta por encima en el ranking)
                esta_encima = torch.sigmoid((S[q][j] - S[q][i]) / TAU)
                por_encima_total += esta_encima
                if libros[j] == libros[q]:
                    por_encima_pos += esta_encima
            # precision en la posicion de i = (positivos arriba) / (total arriba)
            ap += (1 + por_encima_pos) / (1 + por_encima_total)

        total_ap += ap / len(positivos)   # AP media de esta query
        n_queries += 1

    return 1 - total_ap / n_queries       # loss = 1 - AP   (minimizar = subir la AP)


# ------------------------------------------------------------------------------------
# 3) HARD NEGATIVES:  un batch = un libro + los libros mas PARECIDOS a el
#    (asi el modelo aprende a distinguir libros confundibles, no obvios)
# ------------------------------------------------------------------------------------
def batch_de_libros_confundibles(libro_ancla, vector_por_libro, N=12):
    similitudes = vector_por_libro @ vector_por_libro[libro_ancla]   # parecido con todos
    return similitudes.argsort(descending=True)[:N]                  # los N mas parecidos


# ------------------------------------------------------------------------------------
# 4) ENTRENAMIENTO:  el bucle principal
# ------------------------------------------------------------------------------------
def entrenar(encoder, datos, vector_por_libro, epocas=15):
    opt = torch.optim.Adam(encoder.parameters(), lr=1e-3)

    for epoca in range(epocas):
        for libro_ancla in range(len(datos)):
            libros_batch = batch_de_libros_confundibles(libro_ancla, vector_por_libro)

            # construir el batch: todos los grafos de esos libros
            grafos, etiquetas = [], []
            for libro in libros_batch:
                for grafo in datos[libro]:      # cada libro tiene varios grafos
                    grafos.append(grafo)
                    etiquetas.append(libro)

            # grafo -> vector (con el encoder)
            vectores = torch.stack([encoder(g) for g in grafos])

            # loss AP y correccion del encoder
            loss = smooth_ap_loss(vectores, etiquetas)
            opt.zero_grad()
            loss.backward()      # <-- ajusta el encoder para subir los positivos
            opt.step()


# ------------------------------------------------------------------------------------
# 5) RETRIEVAL (evaluacion):  vector de la query  vs  vectores de la galeria
# ------------------------------------------------------------------------------------
def buscar_libro(encoder, grafo_query, galeria_vectores, galeria_libros):
    v = encoder(grafo_query)                 # query -> vector
    similitudes = galeria_vectores @ v       # UN producto: comparar con todos (rapido)
    mejor = similitudes.argmax()             # el mas parecido
    return galeria_libros[mejor]             # -> libro predicho


# ------------------------------------------------------------------------------------
# RESUMEN:
#   Encoder      : nodos -> vector
#   smooth_ap    : ¿mismo libro arriba?  -> corrige el encoder
#   hard batch   : entrena con libros parecidos (dificiles)
#   retrieval    : vector vs vectores = 1 producto matricial (rapido y escalable)
# ------------------------------------------------------------------------------------