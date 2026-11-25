"""Unnormalized Zernike-like polynomial modes: x,y,defocus,astig x/y,coma x/y,spherical.

W is OPD in mm; gradient has units mm/mm and adds to tangential n*k.
No per-field actuator: one coefficient vector is shared by all fields.
"""


def evaluate_phase(x,y,coeff_nm,radius_mm,ops):
    u=x/radius_mm;v=y/radius_mm;q=u*u+v*v;one=u*0+1;zero=u*0
    b=ops.stack([u,v,2*q-1,u*u-v*v,2*u*v,(3*q-2)*u,(3*q-2)*v,6*q*q-6*q+1])
    du=ops.stack([one,zero,4*u,2*u,2*v,9*u*u+3*v*v-2,6*u*v,24*q*u-12*u])
    dv=ops.stack([zero,one,4*v,-2*v,2*u,6*u*v,3*u*u+9*v*v-2,24*q*v-12*v])
    return (b@coeff_nm)*1e-6,(du@coeff_nm)*1e-6/radius_mm,(dv@coeff_nm)*1e-6/radius_mm
