"""Ordinary NumPy tracing; installing Torch is optional for this script."""
import numpy as np
from ope_optics import Surface,System,Aperture,Rays,trace

if __name__=='__main__':
    ap=Aperture(width_mm=25,height_mm=25)
    lens=System((Surface('front',origin_mm=(0,0,40),radius_mm=75,n_after=1.5,aperture=ap),
        Surface('back',origin_mm=(0,0,45),radius_mm=-75,n_before=1.5,aperture=ap),
        Surface('detector',kind='detector',origin_mm=(0,0,120),aperture=ap)))
    rays=Rays.collimated(np.array([[0,0],[-1,-1],[1,1]],dtype=np.float64))
    result=trace(lens,rays)
    print('Detector intersections [mm]:\n',result.position_mm)
    print('OPL [mm]:',result.opl_mm)
