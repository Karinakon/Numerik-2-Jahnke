# -*- coding: utf-8 -*-
"""
Created on Sun Oct  5 20:26:49 2025

@author: olgak
"""

# %% [markdown]
# # Programmieraufgabe 1: (gedämpftes) Newton-Verfahren
# 
# **Abgabe in den Programmiertutorien am 14. und 15. Mai 2025.**

# %% [markdown]
# Benötigte Module für dieses Notebook:

# %%
import numpy as np

# %% [markdown]
# In diesem Notebook wollen wir das Newton-Verfahren und das gedämpfte Newton-Verfahren zur Approximation einer Nullstelle der Funktion
# $$f: \mathbb{R}^2 \to \mathbb{R}^2, \quad x = (x_1,x_2) \mapsto \begin{pmatrix} 1 - \frac{2}{\exp(x_1-x_2)+1} \\ x_2^3 + x_2 -2 \end{pmatrix}$$
# testen.

# %% [markdown]
# **(a) Schreiben Sie jeweils eine Prozedur, die für einen Vektor $x\in\mathbb{R}^2$ die Funktion bzw. deren Ableitung an der Stelle $x$ berechnet und als `numpy`-array zurückgibt.**

# %%
def f(x):
    f1 = 1 - 2/( np.exp(x[0]-x[1]) + 1)
    f2 = x[1]**3 + x[1] - 2
    return np.array([f1,f2])

# %%


# %%
def fprime(x):
    temp = np.exp(x[0]-x[1])
    d1_f1 = 2/(temp+1)**2 * temp
    d2_f1 = -d1_f1
    d1_f2 = 0
    d2_f2 = 3*x[1]**2 + 1
    return np.array([[d1_f1,d2_f1],[d1_f2,d2_f2]])

# %%
x = np.array([0.0,0.0])
print(f(x))
print(fprime(x))

# %% [markdown]
# **(b) Schreiben Sie eine Prozedur, die das Newton-Verfahren mit den in der Vorlesung besprochenen Kovergenz- und Abbruchkriterien auf eine Funktion $f:\mathbb{R}^n \to \mathbb{R}^n$ für beliebiges $n\in\mathbb{N}$ anwendet.**
# 
# Ihrer Prozedur soll folgende Eingabedaten haben:
# - Einen Vektor `x0`, der den Startwert $x^{(0)}\in\mathbb{R}^n$ für das Newton-Verfahren enthält.
# - Zwei Prozeduren `f` und `fprime`, mit denen Funktions- und Ableitungswerte von $f$ berechnet werden können.
# - Eine Toleranz `tol` und eine maximale Zahl an Iterationen `kMax`, mit denen die Konvergenz- und Abbruchkriterien gesteuert werden können.
# 
# Berücksichtigen Sie außerdem folgendes:
# - Die im Newton-Verfahren auftretenden Gleichungssysteme können Sie mit dem in `numpy` enthaltenen LGS-Löser `np.linalg.solve` lösen.
# - Am Ende der Prozedur sollen alle berechneten Iterierten $x^{(k)}$, $k=0,1,2,...$ an das Hauptprogramm zurückgegeben werden. Geben Sie außerdem eine Meldung aus, ob das Verfahren erfolgreich konvergiert ist, oder ob es wegen Divergenz bzw. wegen Erreichen der maximalen Iterationszahl abgebrochen hat.
# 
# _Hinweis:_ Sie können alle Iterierten zum Beispiel als Zeilen in einer gemeinsamen Matrix speichern. Jedes Mal, wenn eine neue Iterierte berechnet wurde, wird die Matrix dementsprechend um eine Zeile ergänzt. Dazu ist der Befehl `np.vstack` hilfreich. Beispielsweise werden drei Matrizen `A1,A2,A3` derselben Breite mit dem Aufruf `np.vstack((A1,A2,A3))` übereinander gestapelt.

# %%
# Beachte: x0 muss als Zeilenvektor übergeben werden
def newton(x0,f,fprime,tol,kMax):
    delta_x = 2*tol
    k = 0
    x = np.array([x0]) # Matrix, die alle Iterierten als Zeilen enthält
    while np.linalg.norm(delta_x)>tol:
        # neue Newton-Iterierte berechnen und speichern
        delta_x = np.linalg.solve(fprime(x[k,:]),-f(x[k,:]))
        x_new = x[k,:] + delta_x
        x = np.vstack((x,x_new))
        
        # Abbruchkriterium prüfen
        delta_x_dash = np.linalg.solve(fprime(x[k,:]),-f(x_new))
        if np.linalg.norm(delta_x_dash) > np.linalg.norm(delta_x):
            print('Iteration scheint zu divergieren --> Abbruch!')
            return x
            
        # k erhöhen
        k += 1
        if  k == kMax:
            print('Maximale Anzahl an Iterationen erreicht --> Abbruch!')
            return x
                
    print('Newton-Verfahren konvergiert!')
    return x
    

# %% [markdown]
# **(c) Testen Sie Ihre Prozedur für die obige Funktion $f$ mit den Startvektoren $x^{(0)} = (4,2)^T$ und $x^{(0)} = (4,-4)^T$. Verwenden Sie die Parameter `tol = 1e-8` und `kMax = 20`.**
# 
# Geben Sie alle Iterierten aus. Für welchen Startvektor konvergiert das Verfahren? Vergewissern Sie sich im Falle der Konvergenz anhand der Funktionsvorschrift von $f$, dass Sie tatsächlich eine Nullstelle von $f$ erhalten haben. Geben Sie in dem Fall auch den Fehler der einzelnen Iterierten aus. Können Sie die erwartete, quadratische Konvergenz erkennen?

# %% [markdown]
# Startwert $x^{(0)} = (4,2)^T$:

# %%
x0 = np.array([4,2])
tol = 1e-8
kMax = 20
x = newton(x0,f,fprime,tol,kMax)

x_ex = np.array([1,1])
print('k | Iterierte x^(k)           | Fehler')
for k in range(x.shape[0]):
    print(f"{k} | {x[k,0]:+.8f} , {x[k,1]:+.8f} | {np.linalg.norm(x[k,:]-x_ex):.2e}")

# %% [markdown]
# Startwert $x^{(0)} = (4,-4)^T$:

# %%
x0 = np.array([4,-4])
tol = 1e-8
kMax = 20
x = newton(x0,f,fprime,tol,kMax)

x_ex = np.array([1,1])
print('k | Iterierte x^(k)')
for k in range(x.shape[0]):
    print(f"{k} | {x[k,0]:+.8f} , {x[k,1]:+.8f}")

# %% [markdown]
# **(d) Kopieren Sie das Newton-Verfahren von oben und ändern Sie es zum gedämpften Newton-Verfahren ab. Der Parameter $\lambda_{\min}$ soll dabei als zusätzlicher Eingabeparameter übergeben werden, während im ersten Schritt immer mit dem Wert $\lambda = 1$ gestartet wird. Geben Sie zusätzlich zu den Iterierten auch die verwendeten Dämpungsparameter an das Hauptprogramm zurück.**
# 
# _Hinweis:_ Das Schlüsselwort `lambda` hat in Python eine ganz besondere Bedeutung und sollte daher nicht als Variablenname genutzt werden.

# %%
# Beachte: x0 muss als Zeilenvektor übergeben werden
def newton_damped(x0,f,fprime,tol,kMax,lambdaMin):
    delta_x = 2*tol
    k = 0
    lam = 1.0 # Dämpfungsparameter
    lambdaAll = 0
    x = np.array([x0]) # Matrix, die alle Iterierten als Zeilen enthält
    while np.linalg.norm(delta_x)>tol:
        # Ersten Vorschlag für neue Newton-Iterierte berechnen
        delta_x = np.linalg.solve(fprime(x[k,:]),-f(x[k,:]))
        x_new = x[k,:] + lam * delta_x

        # Überprüfe Resultat, verkleinere ggf. den Dämpfungsparameter
        delta_x_dash = np.linalg.solve(fprime(x[k,:]),-f(x_new))
        while np.linalg.norm(delta_x_dash) > np.linalg.norm(delta_x):
            lam = lam/2
            if lam < lambdaMin:
                print('Dämpungsparameter muss zu klein gewählt werden --> Abbruch!')
                return x
            x_new = x[k,:] + lam * delta_x
            delta_x_dash = np.linalg.solve(fprime(x[k,:]),-f(x_new))
        lambdaAll = np.vstack((lambdaAll,lam))

        # Speichere neue Iterierte
        x = np.vstack((x,x_new))
        # Erhöhe lambda
        lam = min(1,2*lam)
        
        # k erhöhen
        k += 1
        if  k == kMax:
            print('Maximale Anzahl an Iterationen erreicht --> Abbruch!')
            return x
                
    print('Gedämpftes Newton-Verfahren konvergiert!')
    return x,lambdaAll
    

# %% [markdown]
# **(e) Wiederholen Sie Teil (c) mit dem gedämpften Newton-Verfahren. Verwenden Sie dabei $\lambda_{\min}=10^{-10}$ und geben Sie die Werte des Dämpungsparameters aus.**

# %% [markdown]
# Startwert $x^{(0)} = (4,2)^T$:

# %%
x0 = np.array([4,2])
tol = 1e-8
kMax = 20
lambdaMin = 1e-10
x,lambdaAll = newton_damped(x0,f,fprime,tol,kMax,lambdaMin)

x_ex = np.array([1,1])
print(' k | Iterierte x^(k)           | lambda   | Fehler  ')
for k in range(x.shape[0]):
    print(f"{k:2.0f} | {x[k,0]:+.8f} , {x[k,1]:+.8f} | {lambdaAll[k,0]:+.5f} | {np.linalg.norm(x[k,:]-x_ex):.2e}")

# %% [markdown]
# Startwert $x^{(0)} = (4,-4)^T$:

# %%
x0 = np.array([4,-4])
tol = 1e-8
kMax = 20
lambdaMin = 1e-10
x,lambdaAll = newton_damped(x0,f,fprime,tol,kMax,lambdaMin)

x_ex = np.array([1,1])
print(' k | Iterierte x^(k)           | lambda   | Fehler  ')
for k in range(x.shape[0]):
    print(f"{k:2.0f} | {x[k,0]:+.8f} , {x[k,1]:+.8f} | {lambdaAll[k,0]:+.5f} | {np.linalg.norm(x[k,:]-x_ex):.2e}")


