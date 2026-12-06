"""d01. Algebra of the closure of the dark clock by the trace law (D = 4, Hubble diamond l = 1/H).
(a) I = (4 pi/15) G l^2 (-T) with H^2 = 8 pi G rho/3  =>  I = (rho - 3p)/(10 rho) = (1 - 3 w_tot)/10.
(b) Mimetic fluid rho = eps + V, p = -V  =>  -T = rho_b + eps + 4V, so V = [10 I rho_tot - rho_b - eps]/4.
(c) w_tot >= -1  <=>  I <= 2/5 ; radiation era I = 0 ; matter era I = 1/10 ; de Sitter I = 2/5.
(d) Mimetic metric g = P g~ with P = -g~^{ab} d_a phi d_b phi, i.e. P = e^{2 sigma}; the trace law e^{2 sigma} = I reads P = I."""
import sympy as sp
G, H, rho, p, rb, eps, V, I, w = sp.symbols('G H rho p rho_b epsilon V I w', real=True)
Iexpr = sp.Rational(4, 15)*sp.pi*G*(rho - 3*p)/H**2
Iexpr = sp.simplify(Iexpr.subs(H, sp.sqrt(8*sp.pi*G*rho/3)))
assert sp.simplify(Iexpr - (rho - 3*p)/(10*rho)) == 0
print('I =', Iexpr)
rho_tot = rb + eps + V; p_tot = -V
sol = sp.solve(sp.Eq(10*I*rho_tot, rho_tot - 3*p_tot), V)
print('closure: V =', sol)
Iw = (1 - 3*w)/10
assert sp.solve(sp.Eq(Iw, sp.Rational(2, 5)), w) == [-1]
assert Iw.subs(w, sp.Rational(1, 3)) == 0 and Iw.subs(w, 0) == sp.Rational(1, 10)
print('I(w=-1) = 2/5, I(w=0) = 1/10, I(w=1/3) = 0 ; I <= 2/5 <=> w_tot >= -1')
print('d01 OK')
