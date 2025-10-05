# -*- coding: utf-8 -*-
"""
Created on Sun Oct  5 20:31:22 2025

@author: olgak
"""

# # Notebook zum QR-Algorithmus

# %% [markdown]
# ### Vorbereitungen

# %% [markdown]
# Wir benötigten in diesem Notebook die folgenden Module:

# %%
import numpy as np
import scipy.linalg as spla  # für Matrixzerlegungen und co
import numpy.random as rnd   # für alles, was mit Zufallszahlen zu tun hat

# %% [markdown]
# Die Prozeduren, die wir in diesem Notebook betrachten, liefern verschiedene Vektoren und Matrizen als Ergebnis. Um diese schöner darstellen zu können, eignen sich die folgenden beiden Prozeduren. Was diese Prozeduren genau tun müssen Sie sich nicht anschauen.

# %%
def printvector(v):
    if v.dtype == "int":
        print(''.join([' {:4}'.format(item) for item in v])+"\n")
    elif v.dtype == "complex128":
        print(''.join([' {:16.3f}'.format(item) for item in v])+"\n")
    else:
        print(''.join([' {:7.3f}'.format(item) for item in v])+"\n")

# %%
def printmatrix(A):
    if A.dtype == "int":
        print('\n'.join([''.join(['  {:4}'.format(item) for item in row]) for row in A])+"\n")
    elif A.dtype == "complex128":
        print('\n'.join([''.join(['  {:16.3f}'.format(item) for item in row]) for row in A])+"\n")   
    else:
        print('\n'.join([''.join(['  {:7.3f}'.format(item) for item in row]) for row in A])+"\n")       

# %% [markdown]
# ### Problemstellung & Modellmatrizen
# In diesem Notebook wollen wir Eigenwerte von Matrizen mit verschiedenen Varianten des QR-Algorithmus approximieren. Zunächst konstruieren wir uns dazu ein paar Modellmatrizen, von denen wir die Eigenwerte kennen und mit denen wir die Algorithmen testen können.
# 
# Zur Konstruktion der Matrizen starten wir zunächst mit einer Diagonalmatrix oder einer Blockdiagonalmatrix $D$, und wenden dann eine beliebig ausgewählte Ähnlichkeitstransformation an, d.h. berechnen $A=S^{-1} D S$ für eine invertierbare Matrix $S$. Die Eigenwerte von $A$ entsprechen dann denen von $D$. Der Matrix $A$ selbst sieht man aber die Eigenwerte nicht direkt an.
# 
# Konkret verwenden wir
# $$
# D_1 = \begin{pmatrix} 2 \\ & 1 \\ && 5 \\ &&& -4 \\ &&&& \frac12 \end{pmatrix}, \qquad
# D_2= \begin{pmatrix} 2+2\mathrm{i} \\ & 1 \\ && 5 \\ &&& -4+1\mathrm{i} \\ &&&& \frac12-3\mathrm{i} \end{pmatrix}, \qquad
# D_3 = \begin{pmatrix} 2 \\ & 1 \\ && 5 \\ &&& 5 \\ &&&& \frac12 \end{pmatrix}, \qquad
# D_4 = \begin{pmatrix} 2 \\ & 1 \\ && 5 \\ &&& -5 \\ &&&& \frac12 \end{pmatrix}, \qquad
# $$
# sowie
# $$
# D_5 = \begin{pmatrix} 2+2\mathrm{i} \\ & 1 \\ && 1 & -1 \\ && 1 & 1 \\ &&&& \frac12-3\mathrm{i} \end{pmatrix} 
# \qquad \text{und} \qquad
# D_6 = \begin{pmatrix} 2 \\ & 1 \\ && 1 & -1 \\ && 1 & 1 \\ &&&& \frac12 \end{pmatrix},
# $$
# und definieren dann $A_i = S^{-1} D_i S$ für $i=1,\ldots,6$ mit der invertierbaren Matrix
# $$ 
# S = \begin{pmatrix} 
#      2 & -1 &  1 &  0 & -1 \\
#     -1 &  1 &  2 &  2 &  2 \\
#     -1 &  0 &  2 & -1 &  1 \\
#     -1 &  2 &  2 &  2 &  1 \\
#      2 & -1 &  2 &  0 & -1 
# \end{pmatrix}.
# $$ 

# %%
# (Block-)Diagonalmatrizen
A1 = np.diag(np.array([2, 1, 5, -4, 1/2]))
A2 = np.diag(np.array([2+2j, 1, 5, -4+1j, 1/2-3j]))
A3 = np.diag(np.array([2, 1, 5,  5, 1/2]))
A4 = np.diag(np.array([2, 1, 5, -5, 1/2]))
A5 = np.array([[2+2j,0,0,0,0],[0,1,0,0,0],[0,0,1,-1,0],[0,0,1,1,0],[0,0,0,0,1/2-3j]])
A6 = np.array([[2,0,0,0,0],[0,1,0,0,0],[0,0,1,-1,0],[0,0,1,1,0],[0,0,0,0,1/2]])

# Ähnlichkeitstransformation
S = np.array([
    [2, -1, 1, 0, -1],
    [-1, 1, 2, 2, 2],
    [-1, 0, 2, -1, 1],
    [-1, 2, 2, 2, 1],
    [2, -1, 2, 0, -1]
])
S_inv = spla.inv(S)

A1 = S_inv @ A1 @ S
A2 = S_inv @ A2 @ S
A3 = S_inv @ A3 @ S
A4 = S_inv @ A4 @ S
A5 = S_inv @ A5 @ S
A6 = S_inv @ A6 @ S

# %% [markdown]
# Für die Matrix $A_1$ gilt dann zum Beispiel:

# %%
print('A_1 =')
printmatrix(A1)

# %% [markdown]
# **(a) Nennen Sie kurz die "Herausforderungen" im Bezug auf die Eigenwerte von $D_3, \ldots, D_6$.**

# %% [markdown]
# - $A_3$ hat einen doppelten Eigenwert (wobei der dazugehörige Eigenraum Dimension 2 hat)
# - $A_4$ hat zwei verschiedene dominierende Eigenwerte
# - $A_5$ hat das komplex-konjugierte Eigenwertpaar $\lambda = 1 \pm 1 \mathrm{i}$, also insbesondere zwei betragsmäßig gleich große Eigenwerte
# - $A_6$: Wie $A_5$, nur dass die Matrix $A_6$ selbst nur reelle Einträge hat

# %% [markdown]
# ## 1.) Naiver QR-Algorithmus

# %% [markdown]
# **(b) Implementieren Sie eine Prozedur `qr_alg_naiv`, die den QR-Algorithmus in der naiven Version auf eine Matrix anwendet. Die Anzahl der Iterationen `kMax` soll dabei als Eingabeparameter übergeben werden.**
# 
# Berechnen Sie die QR-Zerlegungen mithilfe der in `scipy` enthalten Prozedur (also mit `spla.qr(...)`).

# %%
def qr_alg_naiv(A,kMax):
    for k in range(kMax):
        Q,R = spla.qr(A)
        A = R@Q
                
    return A

# %% [markdown]
# **(c) Wenden Sie die Prozedur zunächst auf die Matrizen $A_1$ und $A_2$ an. Wie viele Iterationen `kMax` brauchen Sie für gute Ergebnisse?**

# %%
A_res = qr_alg_naiv(A1,50)
print('Finale Marix:')
printmatrix(A_res)

# %%
A_res = qr_alg_naiv(A2,130)
print('Finale Marix:')
printmatrix(A_res)

# %% [markdown]
# **(d) Wenden Sie die Prozedur nun jeweils mit `kMax = 50` auf die Matrizen $A_3,...,A_6$ an. Beobachten und erklären Sie die Ergebnisse.**

# %% [markdown]
# Matrix $A_3$ mit doppeltem Eigenwert: Algorithmus funktioniert problemlos.

# %%
A_res = qr_alg_naiv(A3,50)
print('Finale Marix:')
printmatrix(A_res)

# %% [markdown]
# Matrix $A_4$ mit zwei verschiedenen, betragsmäßig gleichgroßen Eigenwerten:

# %%
A_res = qr_alg_naiv(A4,50)
print('Finale Marix:')
printmatrix(A_res)

# %% [markdown]
# Algorithmus kann die Eigenwertkomponenten zu den beiden betragsmäßig gleich großen Eigenwerten nicht trennen. Der Diagonalblock hat aber (zwangsweise) die richtigen Eigenwerte.

# %%
B_res = A_res[0:2,0:2]
lam = spla.eigvals(B_res)
print('Eigenwerte des 2x2-Blocks oben links')
printvector(lam)

# %% [markdown]
# Matrix $A_5$ mit komplex konjugiertem Eigenwert-Paar: Ähnlich wie bei $A_4$.

# %%
A_res = qr_alg_naiv(A5,50)
print('Finale Marix:')
printmatrix(A_res)

# %%
B_res = A_res[2:4,2:4]
lam = spla.eigvals(B_res)
print('Eigenwerte des 2x2-Blocks')
printvector(lam)

# %% [markdown]
# Matrix $A_6$ mit komplex konjugiertem Eigenwert-Paar: Ähnlich wie bei $A_4$.

# %%
A_res = qr_alg_naiv(A6,50)
print('Finale Marix:')
printmatrix(A_res)

# %%
B_res = A_res[1:3,1:3]
lam = spla.eigvals(B_res)
print('Eigenwerte des 2x2-Blocks')
printvector(lam)

# %% [markdown]
# ## 2.) Transformation auf Hessenberg-Form
# 
# Als ersten Schritt hin zu einer effizienteren Implementierung wollen wir die Matrizen durch eine Ähnlichkeitstransformation auf Hessenberg-Form bringen.
# 
# **(e) Schreiben Sie eine Prozedur `hess`, die eine Matrix durch eine unitäre Ähnlichkeitstransformation auf Hessenberg-Form bringt (siehe Beweis von Satz 6.22).**
# 
# Hinweise:
# * Berücksichtigen Sie, wie die richtige Householder-Transformation aussieht, die einen Vektor mit **komplexen** Einträgen auf ein Vielfaches des ersten Einheitsvektors spiegelt (siehe Skript).
# * Die verwendeten Householder-Transformationen brauchen Sie nicht speichern, denn wir sind nur an den Eigenwerten von Matrizen interessiert, und die Hessenberg-Matrix, die Ihre Prozedur am Ende liefert, ist ja ähnlich zur Ausgangsmatrix.
# * Bei Vektoren (genauer: eindimensionale `ndarray`) unterscheidet Numpy nicht zwischen Zeilen- und Spaltenvektoren, sondern interpretiert sie (zum Beispiel bei der Matrixmultilplikation) so wie es Sinn macht.
# * Die komplex konjugierte Variante eines Vektors/arrays $v$ erhalten Sie über `v.conj()`.
# * Das dyadische Produkt $vw^\top$ zweier Vektoren $v,w\in\mathbb{C}^n$ erhalten Sie über `np.outer(v,w)`.

# %%
def hess(A):
    n = np.size(A,0) # Anzahl Zeilen/Spalten
    for j in range(n-2):
        # Spiegele erste Spalte von A[j+1:,j:] auf alpha-faches von e_1
        
        # Baue passenden Householder-Vektor zusammen
        x = np.copy(A[j+1:,j]) # Erste Spalte von A[j+1:,j:]
        alpha = - x[0]/np.abs(x[0]) * np.linalg.norm(x)
        v = x
        v[0] -= alpha
        v = v/np.linalg.norm(v)
        
        # Wende Q = I - 2vv^H von links an
        A[j+1,j] = alpha
        A[j+2:,j] = 0
        A[j+1:,j+1:] += np.outer( (-2*v) , v.conj() @ A[j+1:,j+1:] )

        # Wende Q = I - 2vv^H von rechts an
        A[:,j+1:] -= np.outer( A[:,j+1:] @ (2*v) , v.conj() )

    return A

# %% [markdown]
# **(f) Wenden Sie Ihre Prozedur zum Test auf die Matrizen $A_1$ und $A_2$ an. Übergeben Sie dabei nur eine Kopie der Matrizen an die Prozedur `hess`, damit die Ausgangsmatrizen unverändert bleiben. Überprüfen Sie: Haben die Ergebnismatrizen Hessenberg-Struktur? Haben Sie weiterhin die selben Eigenwerte wie die Ausgangsmatrizen (über `spla.eigvals` überprüfbar)?**

# %%
print('Eigenwerte vorher:')
printvector(spla.eigvals(A1))

A1_hess = hess(A1.copy())
print('Matrix in Hessenbergform:')
printmatrix(A1_hess)

print('Eigenwerte nachher:')
printvector(spla.eigvals(A1_hess))

# %%
print('Eigenwerte vorher:')
printvector(spla.eigvals(A2))

A2_hess = hess(A2.copy())
print('Matrix in Hessenbergform:')
printmatrix(A2_hess)

print('Eigenwerte nachher:')
printvector(spla.eigvals(A2_hess))

# %% [markdown]
# ## 3.) QR-Algorithmus mit Shift für Hessenberg Matrizen

# %% [markdown]
# Bevor wir uns um den QR-Algorithmus mit Shift kümmern, bringen wir zunächst alle Modellmatrizen in Hessenberg-Form:

# %%
A1_hess = hess(A1.copy())
A2_hess = hess(A2.copy())
A3_hess = hess(A3.copy())
A4_hess = hess(A4.copy())
A5_hess = hess(A5.copy())
A6_hess = hess(A6.copy())

# %% [markdown]
# Nun wollen wir den QR-Algorithmus mit Shift für eine Hessenberg-Matrix $H$ implementieren. Dabei verwenden wird immer das letzte Element $\mu = h_{n,n}$ von $H$ als Shift. Wir iterieren so lange, bis Deflation auftritt, in dem Sinne, dass
# $$
# |h_{n,n-1}| \leq \texttt{eps} \left( |h_{n-1,n-1,}| + |h_{n,n}| \right)
# $$
# mit der Maschinengenauigkeit $\texttt{eps}$ gilt.

# %% [markdown]
# **(g) Implementieren Sie den eben beschriebenen QR-Algorithmus mit Shift. Sobald Deflation auftritt, soll die Prozedur beendet werden und dabei den isolierten Eigenwert sowie die Restmatrix ausgeben.**
# 
# Hinweise:
# * Verwenden Sie wieder einen Parameter `kMax`, um die maximale Iterationszahl festzulegen, falls es nicht vorzeitig zu Deflation kommen sollte. In diesem Fall soll nur die letzte Iterierte ausgegeben werden.
# * Die Maschinengenauigkeit (für 64Bit-Gleitkommazahlen) erhalten Sie über `np.finfo(np.float64).eps`.
# * Stellen Sie sicher, dass Ihre Prozedur auch für $1\times1$-Matrizen ein sinnvolles Ergebnis liefert.
# 
# Testen Sie Ihre Prozedur mit den Matrizen `A1_hess` und `A2_hess`. Lassen Sie Python auch die Eigenwerte der Restmatrix berechnen und überprüfen Sie, ob die Ergebnisse Sinn ergeben.

# %%
def qr_alg_shift(H,kMax):
    ep = np.finfo(np.float64).eps # Maschinengenauigkeit
    n = np.size(H,0)
    if n == 1:
        print('Isolierter Eigenwert:',H)
        print('Keine Restmatrix')
        return
    else:
        for k in range(kMax):
            mu = H[-1,-1]
            Q,R = spla.qr(H-mu*np.eye(n))
            H = R@Q + mu*np.eye(n)

            if np.abs(H[-1,-2]) <= ep * (np.abs(H[-1,-1]) + np.abs(H[-2,-2])):
                print('Deflation in Schritt',k)
                print('Isolierter Eigenwert:',mu)
                print('Restmatrix:')
                printmatrix(H[0:-1,0:-1])
                print('Eigenwerte der Restmatrix:')
                printvector(spla.eigvals(H[0:-1,0:-1]))
                return 
                                
        print('Abbruch: kMax erreicht! Letzte Iterierte:')
        printmatrix(H)
        
    return []

# %%
printmatrix(A2_hess)

# %%
qr_alg_shift(A2_hess,100)

# %% [markdown]
# **(h) Erweitern Sie Ihre Prozedur aus Teil (g) folgendermaßen: Sobald Deflation auftritt, rufen Sie die Prozedur rekursiv auf, um den QR-Algorithmus mit der Restmatrix erneut zu starten. Speichern Sie dann den isolierten Eigenwert sowie die Eigenwerte der Restmatrix in einem Vektor, den Sie am Ende zurückgeben. Achten Sie hier besonders darauf, dass Ihre Prozedur für $1\times1$-Matrizen sinnvoll agiert.**

# %%
def qr_alg_shift(H,kMax):
    ep = np.finfo(np.float64).eps # Maschinengenauigkeit
    n = np.size(H,0)
    if n == 1:
        return H
    else:
        for k in range(kMax):
            mu = H[-1,-1]
            Q,R = spla.qr(H-mu*np.eye(n))
            H = R@Q + mu*np.eye(n)

            if np.abs(H[-1,-2]) <= ep * (np.abs(H[-1,-1]) + np.abs(H[-2,-2])):
                print('Deflation in Schritt',k,'. Isolierter EW ',mu,'. Größe Restmatrix',n-1,'x',n-1,'.')
                lam = qr_alg_shift(H[0:-1,0:-1],kMax)
                lam = np.append(lam,mu)
                return lam
                                
        print('Abbruch: kMax erreicht! Restmatrix:')
        printmatrix(H)
        return []

# %% [markdown]
# **(i) Sofern kein Abbruch wegen Erreichen der maximalen Iterationszahl erfolgt, sollte Ihre Prozedur aus Teil (h) einen Vektor mit allen Eigenwerten der eingegebenen Matrix $H$ berechnen. Überprüfen Sie dies zunächst anhand der Matrizen `A1_hess` und `A2_hess`. Wenn für diese Matrizen alles funktioniert, testen Sie auch die Matrizen `A3_hess`,...,`A6_hess`. Mit welchen Matrizen kommt die Prozedur (nicht) klar? Haben Sie eine Idee, warum? Beobachten Sie außerdem auch die Anzahl an Iterationen, die insgesamt durchgeführt wird, insbesondere im Vergleich zu den Aufgabenteilen (c) und (d).**

# %%
lam = qr_alg_shift(A4_hess,100)
print('Berechnete Eigenwerte:')
printvector(lam)

# %%
lam = qr_alg_shift(A6_hess,100)
print('Berechnete Eigenwerte:')
printvector(lam)

# %% [markdown]
# Mit den Matrizen $A_1,...,A_5$ kommt der Algorithmus klar, nur mit $A_6$ nicht. Grund: $A_6$ ist eine reelle Matrix, und auch im Algorithmus bleibt dann alles reell. Das verursacht zwei Probleme:
# * Die Einträge der Iterierten bleiben reell, also kann $h_{n,n}$ niemals einem der Eigenwerte $1\pm \mathrm{i}$ enstprechen.
# * Die Shifts sind nur reell. Das heißt: Es gibt niemals einen Shift, der näher zum Eigenwert $1+1\mathrm{i}$ ist als zu $1-1\mathrm{i}$ oder anders herum. Der QR-Alg kann zwischen den beiden Eigenwerten "nicht unterscheiden".

# %% [markdown]
# Natürlich können wir unsere Prozedur jetzt auch auf andere Matrizen als die Modellmatrizen anwenden, und so die Eigenwerte (quasi) beliebiger Matrizen berechnen. Hier zum Beispiel für eine zufällige Matrix mit komplexen Einträgen: 

# %%
n = 20
A = rnd.rand(n,n) + 1j*rnd.rand(n,n)
A_hess = hess(A)

print('Eigenwerte laut Python:')
printvector(spla.eigvals(A_hess))

print('Eigenwerte selbst berechnet:')
printvector(qr_alg_shift(A_hess,50))

# %%



