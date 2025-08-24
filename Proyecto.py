import numpy as np
import sympy as sp

# ---------------------- ECUACIONES NO LINEALES ----------------------
def biseccion(f, a, b, tol=1e-6, max_iter=100):
    for i in range(max_iter):
        c = (a + b) / 2
        if abs(f(c)) < tol:
            return c
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    return c

def heun(f, x0, y0, h, n):
    x, y = x0, y0
    for _ in range(n):
        k1 = f(x, y)
        y_predict = y + h * k1
        k2 = f(x + h, y_predict)
        y += (h / 2) * (k1 + k2)
        x += h
    return y
def horner(coef, x):
    result = coef[0]
    for c in coef[1:]:
        result = result * x + c
    return result

def muller(f, x0, x1, x2, tol=1e-6, max_iter=100):
    for _ in range(max_iter):
        h1 = x1 - x0
        h2 = x2 - x1
        δ1 = (f(x1) - f(x0)) / h1
        δ2 = (f(x2) - f(x1)) / h2
        d = (δ2 - δ1) / (h2 + h1)
        b = δ2 + h2 * d
        D = (b**2 - 4 * f(x2) * d)**0.5
        if abs(b + D) > abs(b - D):
            E = b + D
        else:
            E = b - D
        h = -2 * f(x2) / E
        x = x2 + h
        if abs(h) < tol:
            return x
        x0, x1, x2 = x1, x2, x
    return x

def falsa_posicion(f, a, b, tol=1e-6, max_iter=100):
    for i in range(max_iter):
        c = b - (f(b) * (a - b)) / (f(a) - f(b))
        if abs(f(c)) < tol:
            return c
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    return c

def newton_raphson(f, df, x0, tol=1e-6, max_iter=100):
    for _ in range(max_iter):
        x1 = x0 - f(x0)/df(x0)
        if abs(x1 - x0) < tol:
            return x1
        x0 = x1
    return x0

def secante(f, x0, x1, tol=1e-6, max_iter=100):
    for _ in range(max_iter):
        fx0 = f(x0)
        fx1 = f(x1)
        if fx1 - fx0 == 0:
            return x1
        x2 = x1 - fx1 * (x1 - x0)/(fx1 - fx0)
        if abs(x2 - x1) < tol:
            return x2
        x0, x1 = x1, x2
    return x1

# ---------------------- SISTEMAS DE ECUACIONES LINEALES ----------------------
def gauss(A, b):
    return np.linalg.solve(A, b)

def gauss_jordan(A, b):
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1,1)])
    for i in range(n):
        Ab[i] = Ab[i] / Ab[i,i]
        for j in range(n):
            if i != j:
                Ab[j] = Ab[j] - Ab[j,i]*Ab[i]
    return Ab[:, -1]

def jacobi(A, b, x0=None, tol=1e-6, max_iter=100):
    n = len(b)
    x = np.zeros_like(b) if x0 is None else x0
    for _ in range(max_iter):
        x_new = np.zeros_like(x)
        for i in range(n):
            s = sum(A[i][j]*x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s)/A[i][i]
        if np.linalg.norm(x_new - x) < tol:
            return x_new
        x = x_new
    return x

def gauss_seidel(A, b, x0=None, tol=1e-6, max_iter=100):
    n = len(b)
    x = np.zeros_like(b) if x0 is None else x0
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s1 = sum(A[i][j]*x[j] for j in range(i))
            s2 = sum(A[i][j]*x_old[j] for j in range(i+1, n))
            x[i] = (b[i] - s1 - s2)/A[i][i]
        if np.linalg.norm(x - x_old) < tol:
            return x
    return x

# ---------------------- INTERPOLACIÓN ----------------------
def lagrange(x, y, xp):
    n = len(x)
    yp = 0
    for i in range(n):
        p = 1
        for j in range(n):
            if i != j:
                p *= (xp - x[j]) / (x[i] - x[j])
        yp += p * y[i]
    return yp

def newton_divididas(x, y):
    n = len(x)
    coef = np.copy(y)
    for j in range(1, n):
        for i in range(n-1, j-1, -1):
            coef[i] = (coef[i] - coef[i-1]) / (x[i] - x[i-j])
    return coef

def hermite(x, y, dy, xp):
    n = len(x)
    z = np.zeros(2*n)
    Q = np.zeros((2*n, 2*n))
    for i in range(n):
        z[2*i] = z[2*i+1] = x[i]
        Q[2*i][0] = Q[2*i+1][0] = y[i]
        Q[2*i+1][1] = dy[i]
        if i != 0:
            Q[2*i][1] = (Q[2*i][0] - Q[2*i-1][0]) / (z[2*i] - z[2*i-1])
        else:
            Q[2*i][1] = dy[i]
    for i in range(2, 2*n):
        for j in range(2, i+1):
            Q[i][j] = (Q[i][j-1] - Q[i-1][j-1]) / (z[i] - z[i-j])
    result = Q[0][0]
    product = 1
    for i in range(1, 2*n):
        product *= (xp - z[i-1])
        result += Q[i][i] * product
    return result


# ---------------------- MÍNIMOS CUADRADOS ----------------------
def minimos_cuadrados(x, y):
    A = np.vstack([x, np.ones(len(x))]).T
    m, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return m, b

# ---------------------- DERIVACIÓN E INTEGRACIÓN ----------------------
def trapecios(f, a, b, n):
    h = (b - a)/n
    s = f(a) + f(b)
    for i in range(1, n):
        s += 2 * f(a + i*h)
    return (h/2) * s

def simpson13(f, a, b, n):
    if n % 2 == 1:
        n += 1
    h = (b - a)/n
    s = f(a) + f(b)
    for i in range(1, n):
        s += 4 * f(a + i*h) if i % 2 == 1 else 2 * f(a + i*h)
    return s * h / 3

def simpson38(f, a, b, n):
    if n % 3 != 0:
        n += 3 - n % 3
    h = (b - a)/n
    s = f(a) + f(b)
    for i in range(1, n):
        if i % 3 == 0:
            s += 2 * f(a + i*h)
        else:
            s += 3 * f(a + i*h)
    return 3*h*s/8

# ---------------------- ECUACIONES DIFERENCIALES ----------------------
def euler(f, x0, y0, h, n):
    x, y = x0, y0
    for _ in range(n):
        y += h * f(x, y)
        x += h
    return y

def runge_kutta(f, x0, y0, h, n, orden=4):
    x, y = x0, y0
    for _ in range(n):
        if orden == 2:
            k1 = f(x, y)
            k2 = f(x + h, y + h * k1)
            y += h/2 * (k1 + k2)
        elif orden == 4:
            k1 = f(x, y)
            k2 = f(x + h/2, y + h/2 * k1)
            k3 = f(x + h/2, y + h/2 * k2)
            k4 = f(x + h, y + h * k3)
            y += (h/6)*(k1 + 2*k2 + 2*k3 + k4)
        x += h
    return y

# ---------------------- MENÚ INTERACTIVO ----------------------
if __name__ == "__main__":
    while True:
        print("\n--- MÉTODOS NUMÉRICOS ---")
        print("1. Bisección")
        print("2. Falsa Posición")
        print("3. Newton-Raphson")
        print("4. Secante")
        print("5. Eliminación Gaussiana")
        print("6. Gauss-Jordan")
        print("7. Jacobi")
        print("8. Gauss-Seidel")
        print("9. Interpolación de Lagrange")
        print("10. Interpolación de Newton (Divididas)")
        print("11. Interpolación de Hermite")
        print("12. Mínimos Cuadrados")
        print("13. Regla del Trapecio")
        print("14. Simpson 1/3")
        print("15. Simpson 3/8")
        print("16. Euler")
        print("17. Runge-Kutta")
        print("18. Heun")
        print("19. Horner")
        print("20. Muller")

        print("0. Salir")
        opcion = input("Selecciona una opción: ")

        if opcion == "0":
            break

        elif opcion == "1":
            f_str = input("Ingresa la función f(x): ")
            f = lambda x: eval(f_str)
            a = float(input("a = "))
            b = float(input("b = "))
            print("Raíz aproximada:", biseccion(f, a, b))

        elif opcion == "2":
            f_str = input("Ingresa la función f(x): ")
            f = lambda x: eval(f_str)
            a = float(input("a = "))
            b = float(input("b = "))
            print("Raíz aproximada:", falsa_posicion(f, a, b))

        elif opcion == "3":
            f_str = input("Ingresa f(x): ")
            df_str = input("Ingresa f'(x): ")
            f = lambda x: eval(f_str)
            df = lambda x: eval(df_str)
            x0 = float(input("x0 = "))
            print("Raíz aproximada:", newton_raphson(f, df, x0))

        elif opcion == "4":
            f_str = input("f(x) = ")
            f = lambda x: eval(f_str)
            x0 = float(input("x0 = "))
            x1 = float(input("x1 = "))
            print("Raíz aproximada:", secante(f, x0, x1))

        elif opcion == "5":
            A = eval(input("Matriz A: "))
            b = eval(input("Vector b: "))
            print("Solución:", gauss(np.array(A), np.array(b)))

        elif opcion == "6":
            A = eval(input("Matriz A: "))
            b = eval(input("Vector b: "))
            print("Solución:", gauss_jordan(np.array(A), np.array(b)))

        elif opcion == "7":
            A = eval(input("Matriz A: "))
            b = eval(input("Vector b: "))
            print("Solución:", jacobi(np.array(A), np.array(b)))

        elif opcion == "8":
            A = eval(input("Matriz A: "))
            b = eval(input("Vector b: "))
            print("Solución:", gauss_seidel(np.array(A), np.array(b)))

        elif opcion == "9":
            x = eval(input("Valores x: "))
            y = eval(input("Valores y: "))
            xp = float(input("Punto a interpolar xp: "))
            print("Resultado:", lagrange(np.array(x), np.array(y), xp))

        elif opcion == "10":
            x = eval(input("x: "))
            y = eval(input("y: "))
            coef = newton_divididas(np.array(x), np.array(y))
            print("Coeficientes del polinomio:", coef)

        elif opcion == "11":
            x = eval(input("x: "))
            y = eval(input("y: "))
            dy = eval(input("y': "))
            xp = float(input("xp: "))
            print("Resultado:", hermite(np.array(x), np.array(y), np.array(dy), xp))

        elif opcion == "12":
            x = eval(input("x: "))
            y = eval(input("y: "))
            m, b = minimos_cuadrados(np.array(x), np.array(y))
            print(f"Ajuste lineal: y = {m}x + {b}")

        elif opcion == "13":
            f_str = input("f(x): ")
            f = lambda x: eval(f_str)
            a = float(input("a: "))
            b = float(input("b: "))
            n = int(input("n: "))
            print("Resultado:", trapecios(f, a, b, n))

        elif opcion == "14":
            f_str = input("f(x): ")
            f = lambda x: eval(f_str)
            a = float(input("a: "))
            b = float(input("b: "))
            n = int(input("n: "))
            print("Resultado:", simpson13(f, a, b, n))

        elif opcion == "15":
            f_str = input("f(x): ")
            f = lambda x: eval(f_str)
            a = float(input("a: "))
            b = float(input("b: "))
            n = int(input("n: "))
            print("Resultado:", simpson38(f, a, b, n))

        elif opcion == "16":
            f_str = input("f(x, y): ")
            f = lambda x, y: eval(f_str)
            x0 = float(input("x0: "))
            y0 = float(input("y0: "))
            h = float(input("h: "))
            n = int(input("n: "))
            print("Resultado:", euler(f, x0, y0, h, n))

        elif opcion == "17":
            f_str = input("f(x, y): ")
            f = lambda x, y: eval(f_str)
            x0 = float(input("x0: "))
            y0 = float(input("y0: "))
            h = float(input("h: "))
            n = int(input("n: "))
            orden = int(input("Orden (2 o 4): "))
            print("Resultado:", runge_kutta(f, x0, y0, h, n, orden))

        elif opcion == "18":
            f_str = input("f(x, y): ")
            f = lambda x, y: eval(f_str)
            x0 = float(input("x0: "))
            y0 = float(input("y0: "))
            h = float(input("h: "))
            n = int(input("n: "))
            print("Resultado:", heun(f, x0, y0, h, n))

        elif opcion == "19":
            coef = eval(input("Coeficientes del polinomio (mayor a menor grado): "))
            x = float(input("x: "))
            print("Resultado:", horner(coef, x))

        elif opcion == "20":
            f_str = input("f(x): ")
            f = lambda x: eval(f_str)
            x0 = float(input("x0: "))
            x1 = float(input("x1: "))
            x2 = float(input("x2: "))
            print("Raíz aproximada:", muller(f, x0, x1, x2))


        else:
            print("Opción inválida. Intenta de nuevo.")
