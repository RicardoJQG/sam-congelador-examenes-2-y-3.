"""Gemelo digital del congelador. Ejecutar con python examen2.py."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
import numpy as np

# Permite crear gráficas y PDF en equipos sin interfaz gráfica.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Modelo térmico de tres estados

@dataclass(frozen=True)
class Parametros:
    Ca: float = 6000.0
    Cp: float = 60000.0
    Cw: float = 30000.0
    Gaw: float = 8.0
    Gap: float = 3.0
    Gwe: float = 0.8
    Gs: float = 0.15
    Gd: float = 12.0

    def __post_init__(self):
        values = np.array(list(vars(self).values()))
        if not np.all(np.isfinite(values)):
            raise ValueError('Todos los parámetros deben ser finitos.')
        if min(self.Ca, self.Cp, self.Cw) <= 0:
            raise ValueError('Las capacidades deben ser positivas.')
        if min(self.Gaw, self.Gap, self.Gwe, self.Gs, self.Gd) < 0:
            raise ValueError('Las conductancias no pueden ser negativas.')


ESTADO_INICIAL = (-25.0, -25.0, -20.45)



def matrices(p=Parametros(), puerta=0):
    """Devuelve A [1/s], B para u=[qc, Te]; puerta es 0 o 1."""
    if puerta not in (0, 1):
        raise ValueError('El modo de puerta debe ser 0 o 1.')
    g = p.Gs + p.Gd * puerta
    A = np.array([
        [-(p.Gaw + p.Gap + g)/p.Ca, p.Gap/p.Ca, p.Gaw/p.Ca],
        [p.Gap/p.Cp, -p.Gap/p.Cp, 0.0],
        [p.Gaw/p.Cw, 0.0, -(p.Gwe + p.Gaw)/p.Cw],
    ])
    B = np.array([[-1/p.Ca, g/p.Ca], [0.0, 0.0], [0.0, p.Gwe/p.Cw]])
    return A, B



def derivada(x, qc=0.0, Te=25.0, p=Parametros(), puerta=0):
    """Balances físicos explícitos; qc positivo representa extracción."""
    if puerta not in (0, 1):
        raise ValueError('El modo de puerta debe ser 0 o 1.')
    if not np.isfinite(qc) or qc < 0 or not np.isfinite(Te):
        raise ValueError('qc debe ser no negativo y las entradas finitas.')
    Ta, Tp, Tw = np.asarray(x, dtype=float)
    g = p.Gs + p.Gd * puerta
    return np.array([
        (p.Gaw*(Tw-Ta) + p.Gap*(Tp-Ta) + g*(Te-Ta) - qc)/p.Ca,
        p.Gap*(Ta-Tp)/p.Cp,
        (p.Gwe*(Te-Tw) + p.Gaw*(Ta-Tw))/p.Cw,
    ])



def simular_constante(duracion_s=3600.0, dt_s=1.0, qc=0.0, Te=25.0,
                     x0=ESTADO_INICIAL, p=Parametros(), puerta=0):
    """RK4 con entradas y modo constantes. Todavía no incluye termostato.

    Devuelve tiempos (n,) y estados (n,3), incluyendo ambas fronteras.
    Se exige un número entero de pasos para evitar cambiar el paso final.
    """
    if not np.isfinite(duracion_s) or not np.isfinite(dt_s) or min(duracion_s, dt_s) <= 0:
        raise ValueError('La duración y el paso deben ser positivos y finitos.')
    n = round(duracion_s/dt_s)
    if not np.isclose(n*dt_s, duracion_s, rtol=0, atol=1e-9):
        raise ValueError('La duración debe ser múltiplo del paso.')
    initial = np.asarray(x0, dtype=float)
    if initial.shape != (3,) or not np.all(np.isfinite(initial)):
        raise ValueError('El estado inicial debe contener tres temperaturas finitas.')
    derivada(initial, qc, Te, p, puerta)  # valida entradas
    A, B = matrices(p, puerta)
    forcing = B @ np.array([qc, Te])
    t = np.arange(n+1)*dt_s
    x = np.empty((n+1, 3))
    x[0] = initial
    for k in range(n):
        k1 = A @ x[k] + forcing
        k2 = A @ (x[k] + dt_s*k1/2) + forcing
        k3 = A @ (x[k] + dt_s*k2/2) + forcing
        k4 = A @ (x[k] + dt_s*k3) + forcing
        x[k+1] = x[k] + dt_s*(k1 + 2*k2 + 2*k3 + k4)/6
    return t, x

# Verificación térmica con extracción constante


def ejecutar_paso_01(resultados):
    out = resultados / "paso_01"
    out.mkdir(parents=True, exist_ok=True)
    p = Parametros()
    checks = {}
    eq = np.full(3, 25.0)
    _, xe = simular_constante(x0=eq)
    checks['equilibrio_ambiente'] = bool(np.allclose(xe, 25.0, rtol=0, atol=1e-12))
    errors = []
    energy_errors = []
    for door in (0, 1):
        for state in ([25,25,25], [-25,-25,-20.45], [-24,-22,-19]):
            for qc in (0, 250):
                A, B = matrices(p, door)
                dx = derivada(state, qc, 25, p, door)
                errors.append(np.max(np.abs(dx - A @ state - B @ [qc, 25])))
                # Al sumar balances, los intercambios internos se cancelan.
                external = p.Gwe*(25-state[2]) + (p.Gs+p.Gd*door)*(25-state[0]) - qc
                energy_errors.append(abs(np.array([p.Ca,p.Cp,p.Cw]) @ dx - external))
    checks['balances_coinciden_con_matrices'] = bool(max(errors) < 1e-12)
    checks['conservacion_energia'] = bool(max(energy_errors) < 1e-10)
    dx0 = derivada(ESTADO_INICIAL)
    dx250 = derivada(ESTADO_INICIAL, qc=250)
    checks['aire_calienta_sin_extraccion'] = bool(dx0[0] > 0)
    checks['aire_enfria_con_extraccion'] = bool(dx250[0] < 0)
    checks['signo_y_magnitud_extraccion'] = bool(np.isclose(dx250[0]-dx0[0], -250/p.Ca))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    results = {}
    for ax, qc, name in zip(axes, (0,250), ('sin_extraccion','extraccion_constante')):
        t, x = simular_constante(qc=qc)
        _, fine = simular_constante(qc=qc, dt_s=0.5)
        difference = np.max(np.abs(x - fine[::2]), axis=0)
        checks[name+'_paso_convergente'] = bool(np.max(difference) < 1e-5)
        checks[name+'_retardo_producto'] = bool(abs(x[60,1]-x[0,1]) < abs(x[60,0]-x[0,0]))
        if qc == 0:
            checks['temperaturas_suben_sin_extraccion'] = bool(np.all(x[-1] > x[0]))
        else:
            checks['producto_se_enfria'] = bool(x[-1,1] < x[0,1])
        results[name] = {'qc_W':qc, 'final_C':x[-1].tolist(), 'diferencia_max_1s_05s_C':difference.tolist()}
        np.savetxt(out/(name+'.csv'), np.column_stack([t,x]), delimiter=',',
                   header='tiempo_s,Ta_C,Tp_C,Tw_C', comments='')
        for i, label, color in zip(range(3), ('Aire','Producto','Paredes'), ('#1477aa','#df6b24','#507f53')):
            ax.plot(t/60, x[:,i], label=label, color=color, linewidth=1.8)
        ax.set(title=f'Extracción constante: {qc} W', xlabel='Tiempo (min)')
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    axes[0].set_ylabel('Temperatura (°C)')
    fig.suptitle('Paso 1 · Respuesta térmica sin termostato ni ruido', fontsize=13)
    fig.tight_layout()
    fig.savefig(out/'respuesta_termica.png', dpi=180)
    plt.close(fig)
    record = {'etapa':1, 'integrador':'RK4', 'horizonte_s':3600, 'pasos_s':[1,0.5],
              'estado_inicial_C':ESTADO_INICIAL, 'ambiente_C':25, 'puerta':0,
              'parametros':vars(p), 'aleatoriedad':'ninguna; etapa determinista',
              'pendiente':'termostato, eventos de puerta, sensores e incertidumbre',
              'chequeos':checks, 'experimentos':results,
              'residuo_max_balance_energia_W':max(energy_errors)}
    (out/'validacion.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# Evidencia del paso 1', '',
             'Ensayo diagnóstico de 1 h con extracción constante. No representa todavía la operación regulada de 12 h.', '',
             '| Comprobación | Resultado |', '|---|---|']
    lines += [f'| {key} | {"Cumple" if value else "FALLA"} |' for key,value in checks.items()]
    lines += ['', 'Orden de resultados: aire, producto, paredes.']
    for name, r in results.items():
        lines += ['', f'## {name}', f'Temperaturas a 60 min (°C): {r["final_C"]}.',
                  f'Diferencias máximas entre pasos de 1 y 0,5 s (°C): {r["diferencia_max_1s_05s_C"]}.']
    lines += ['', 'La comparación de pasos comprueba discretización; no es una incertidumbre de medición.',
              'Fuente: Separata_modelo_congelador_SAM_2026_2.pdf, pp. 3-4 y pruebas físicas de p. 6.']
    (out/'evidencia.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(record, ensure_ascii=True, indent=2))
    if not all(checks.values()):
        raise AssertionError('Hay comprobaciones físicas o numéricas pendientes; revisar validacion.json.')

# Termostato y aperturas de puerta


def mapa(puerta, potencia):
    A, B = matrices(puerta=puerta)
    M = np.zeros((4, 4))
    M[:3, :3] = A
    M[:3, 3] = B @ [potencia, 25.]
    I = np.eye(4)
    return I + M @ (I + M/2 @ (I + M/3 @ (I + M/4)))


def eventos(semilla):
    rng = np.random.default_rng(semilla)
    fin = 0
    while True:
        inicio = fin + rng.exponential(7200)
        if inicio >= 43200:
            return
        fin = inicio + rng.uniform(20, 90)
        yield inicio, fin


def simular(aperturas):
    puerta = np.zeros(43200, dtype=int)
    for inicio, fin in aperturas:
        puerta[int(np.ceil(inicio)):int(np.ceil(fin))] = 1
    mapas = {(d,q): mapa(d,q) for d in (0,1) for q in (0,250)}
    x = np.ones((43201,4))
    x[0,:3] = ESTADO_INICIAL
    q = 0
    potencias = np.zeros(43200, dtype=int)
    for k,d in enumerate(puerta):
        if x[k,0] >= -24:
            q = 250
        elif x[k,0] <= -26:
            q = 0
        potencias[k] = q
        x[k+1] = mapas[d,q] @ x[k]
    return x[:,:3], puerta, potencias


def ejecutar_paso_02(resultados):
    out = resultados / "paso_02"
    out.mkdir(parents=True, exist_ok=True)
    t = np.arange(43201)
    casos = {"cerrada": [], "manual": [(7200,7260)], "aleatoria": list(eventos(101))}
    datos = {}
    fig, axes = plt.subplots(3,1,figsize=(10,7),sharex=True,sharey=True)
    for ax,(nombre, aperturas) in zip(axes, casos.items()):
        x,d,q = simular(aperturas)
        datos[nombre] = x
        # Cada registro contiene el modo y la extracción aplicados desde ese instante.
        np.savetxt(out/(nombre+".csv"), np.column_stack((t[:-1:10],x[:-1:10],d[::10],q[::10])),
                   delimiter=",",header="tiempo_s,Ta_C,Tp_C,Tw_C,puerta,qc_W",comments="")
        with (out/(nombre+"_eventos.csv")).open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["inicio_s","fin_s"])
            writer.writerows(aperturas)
        assert np.isfinite(x).all()
        assert np.all(q[x[:-1,0]>=-24]==250) and np.all(q[x[:-1,0]<=-26]==0)
        dentro = (x[1:-1,0]>-26) & (x[1:-1,0]<-24)
        assert np.all(q[1:][dentro]==q[:-1][dentro])
        ax.plot(t/3600,x[:,0],label="Aire",lw=.7)
        ax.plot(t/3600,x[:,1],label="Producto",lw=1.4)
        for inicio,fin in aperturas:
            ax.axvspan(inicio/3600,fin/3600,color="red",alpha=.35)
        ax.set(title="Puerta "+nombre,ylabel="°C")
        print(nombre, "aperturas",len(aperturas),"rango producto",x[:,1].min(),x[:,1].max())
    delta = datos["manual"]-datos["cerrada"]
    assert np.array_equal(delta[:7201],np.zeros((7201,3)))
    assert delta[7260,0]>0 and delta[7260,1]>0
    print("Diferencia al cierre (aire, producto, paredes), °C:",delta[7260])
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Tiempo (h)")
    fig.tight_layout()
    fig.savefig(out/"operacion.png",dpi=160)
    plt.close(fig)

# Cadena de medición y calibración

NOMBRES = ("RTD","NTC","Pared")
SIGMA = np.array([.15,.35,.20])
AJUSTE = np.array([-40.,-30.,-20.,-10.])
VALIDA = np.array([-35.,-25.,-15.])
CASOS = ("Nominal","Fuga doble","NTC mejorada","Falla 4-6 h")


def resist(t, scale, slope):
    return np.stack([100*scale[0]*(1+.00385*slope[0]*t[...,0]),
                     1e4*scale[1]*np.exp(3950*slope[1]*(1/(t[...,1]+273.15)-1/298.15))],axis=-1)


def medir(t,scale,slope,bias,noise):
    noisy=t+bias+noise
    r=resist(noisy,scale,slope)
    frac=r/(r+np.array([100.,1e5]))
    codes=np.clip(np.rint(65535*frac),0,65535)
    sat=(codes==0)|(codes==65535)
    rr=np.array([100.,1e5])*codes/np.clip(65535-codes,1,None)
    raw=np.stack([(rr[...,0]/100-1)/.00385,
                  1/(1/298.15+np.log(np.maximum(rr[...,1],1e-20)/1e4)/3950)-273.15,
                  noisy[...,2]],axis=-1)
    return raw,sat


def instrumento(seed,mejora):
    rng=np.random.default_rng(seed)
    scale=rng.uniform(.999,1.001,2)
    slope=rng.uniform(.995,1.005,2)
    bias=rng.uniform(-.3,.3,3)
    sd=SIGMA.copy()
    if mejora: sd[1]=.20
    def tomar(t):
        return medir(t,scale,slope,bias,rng.normal(size=t.shape)*sd)
    def bath(levels):
        t=np.broadcast_to(levels[:,None,None],(len(levels),16,3))
        ref=levels+rng.normal(0,.05,len(levels))
        return tomar(t)[0],ref
    raw,ref=bath(AJUSTE)
    means=raw.mean(axis=1)
    coef=np.array([np.polyfit(means[:,j],ref,1) for j in range(3)])
    def lectura(t):
        r,s=tomar(t)
        return r*coef[:,0]+coef[:,1],s
    val,refv=bath(VALIDA)
    return lectura,(val*coef[:,0]+coef[:,1]-refv[:,None,None])


def verificar_cadena_ideal(out):
    rows=[]
    for t in (-40.,-35.,-30.,-25.,-20.,-15.,-10.):
        temp=np.array([t,t,t])
        r=resist(temp,np.ones(2),np.ones(2))
        divider=np.array([100,1e5])
        v=3.3*r/(r+divider)
        adc=np.rint(65535*v/3.3)
        ideal=np.array([(r[0]/100-1)/.00385,1/(1/298.15+np.log(r[1]/1e4)/3950)-273.15])
        np.testing.assert_allclose(ideal,t,atol=1e-10)
        y,sat=medir(temp,np.ones(2),np.ones(2),np.zeros(3),np.zeros(3))
        dr=np.array([.385,-3950*r[1]/(t+273.15)**2])
        dT=(r+divider)**2/(65535*divider*abs(dr))
        for j,ch in enumerate(NOMBRES[:2]):
            rows.append(dict(T_C=t,canal=ch,R_ohm=r[j],V=v[j],codigo=int(adc[j]),ideal_C=ideal[j],digital_C=y[j],resolucion_C_LSB=dT[j],saturado=int(sat[j])))
    escribir(out, "cadena_ideal.csv",rows)
    # Controles separados: tolerancia, sesgo fijo y ruido antes del divisor.
    a=[]
    one=np.ones(2)
    for label,scale,slope,bias,noise in [
        ("ADC nominal",one,one,0,0),("R0 y R25 +0.1%",one*1.001,one,0,0),
        ("alpha y beta +0.5%",one,one*1.005,0,0),("sesgo +0.3 C",one,one,.3,0),
        ("ruido de una sigma",one,one,0,SIGMA)]:
        y,_=medir(np.full(3,-25.),scale,slope,bias,noise)
        a.append(dict(etapa=label,**dict(zip(NOMBRES,y))))
    escribir(out, "etapas.csv",a)

# Experimentos, validación e incertidumbre


def escribir(out, nombre, filas):
    with (out/nombre).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=filas[0])
        w.writeheader()
        w.writerows(filas)


def proceso(seed,n,dt=1):
    rng=np.random.default_rng(seed)
    pp=np.array(list(vars(Parametros()).values()))*rng.uniform(.9,1.1,(n,8))
    te=rng.uniform(23,27,n)
    # Ejes: escenario físico, trayectoria, estado homogéneo [Ta,Tp,Tw,1].
    maps=np.zeros((3,n,2,2,4,4))
    for j in range(3):
        for i,values in enumerate(pp):
            p=Parametros(*values)
            if j==1:
                p=Parametros(**(vars(p)|{"Gs":2*p.Gs}))
            for d in (0,1):
                A,B=matrices(p,d)
                for on in (0,1):
                    M=np.zeros((4,4))
                    M[:3,:3]=A*dt
                    M[:3,3]=(B@[250*on,te[i]])*dt
                    I=np.eye(4)
                    maps[j,i,d,on]=I+M@(I+M/2@(I+M/3@(I+M/4)))
    ticks=int(43200/dt)
    door=np.zeros((ticks,n),bool)
    for i in range(n):
        for a,b in eventos(seed*1000+i):
            door[int(np.ceil(a/dt)):int(np.ceil(b/dt)),i]=True
    x=np.ones((3,n,4))
    x[:,:,:3]=ESTADO_INICIAL
    on=np.zeros((3,n),bool)
    idx=np.arange(n)
    jdx=np.arange(3)[:,None]
    X=np.empty((3,4320,n,3))
    Q=np.empty((3,4320,n))
    stable=np.empty((4320,n),bool)
    closed=np.zeros(n)
    for k,d in enumerate(door):
        on=np.where(x[:,:,0]>=-24,True,np.where(x[:,:,0]<=-26,False,on))
        applied=on.copy()
        if 14400<=k*dt<21600:
            applied[2]=False
        if k%round(10/dt)==0:
            s=k//round(10/dt)
            X[:,s]=x[:,:,:3]
            Q[:,s]=250*applied
            stable[s]=(closed>=600)&~d
        x=(maps[jdx,idx,d.astype(int),applied.astype(int)]@x[...,None])[...,0]
        closed=np.where(d,0,closed+dt)
    return X,Q,stable,door[::round(10/dt)],te


def cuantiles(out):
    limits=[]
    rows=[]
    for improve in (False,True):
        e=[]
        for i in range(800):
            read,_=instrumento(10000+i,improve)
            e.extend(read(np.full((32,3),-25.))[0]+25)
        e=np.asarray(e)
        limits.append(np.percentile(e,[2.5,97.5],axis=0))
        # Linearización local calibrada: interpolación afín de cuatro baños,
        # ruido de lectura + error común de referencia + media de 16 lecturas por baño.
        sd=SIGMA.copy()
        if improve: sd[1]=.20
        ana=np.sqrt(sd**2+.05**2/4+sd**2/64)
        for j,name in enumerate(NOMBRES):
            rows.append(dict(mejora=improve,canal=name,sigma_analitica=ana[j],sigma_MC=e[:,j].std(),ancho_MC=np.ptp(limits[-1][:,j])))
    escribir(out, "propagacion.csv",rows)
    return limits


def ejecutar_experimentos(out):
    limits = cuantiles(out)
    metric=[]; riesgos=[]; baths=[]
    # Dos lotes estadísticamente independientes. Mismas perturbaciones en los casos pareados.
    for seed,phase,n in [(101,"desarrollo",800),(201,"prueba",200)]:
        for start in range(0,n,50):
            X,Q,stable,door,te=proceso(seed*100+start,50)
            for c,name in enumerate(CASOS):
                phys=[0,1,0,2][c]
                for i in range(50):
                    x=X[phys,:,i]
                    truth=x[:,[0,0,2]]
                    read,val=instrumento(seed*100000+start+i,c==2)
                    y,sat=read(truth)
                    e=y-truth
                    lo,hi=limits[int(c==2)]
                    if phase=="prueba":
                        for group,mask in [("estable",stable[:,i]),("perturbada",~stable[:,i])]:
                            for j,ch in enumerate(NOMBRES):
                                v=e[mask,j]
                                metric.append(dict(caso=name,condicion=group,canal=ch,n=len(v),suma=v.sum(),suma2=v@v,cubiertos=np.sum((v>=lo[j])&(v<=hi[j])),ancho=hi[j]-lo[j],sat=int(sat[mask,j].sum()) if j<2 else 0))
                        baths.append(dict(caso=name,id=start+i,**{ch:np.mean(val[:,:,j]**2) for j,ch in enumerate(NOMBRES)}))
                    p=x[:,1]
                    outside=(p < -50)|(p > -15)
                    # Recuperación tras la falla: retorno del producto a ±0.5 °C de su valor previo.
                    back=np.flatnonzero(abs(p[2160:]-p[1439])<=.5)
                    riesgos.append(dict(fase=phase,caso=name,id=start+i,maxTp=p.max(),exc=int(outside.any()),seg_fuera=10*outside.sum(),rec_min=(back[0]/6 if len(back) else np.nan) if c==3 else np.nan))
                    if phase=="prueba" and start+i==0:
                        np.savetxt(out/("mediciones_"+str(c)+".csv"),np.column_stack([np.arange(4320)*10,Q[phys,:,i],np.full(4320,te[i]),door[:,i],y]),delimiter=",",header="t_s,qc_W,Te_C,puerta,RTD_C,NTC_C,pared_C",comments="")
                        np.savetxt(out/("verdad_"+str(c)+".csv"),x,delimiter=",",header="Ta_C,Tp_C,Tw_C",comments="")
    escribir(out, "trayectorias.csv",riesgos)
    escribir(out, "banos_prueba.csv",baths)
    resumen=[]
    for c in CASOS:
        for g in ("estable","perturbada"):
            for ch in NOMBRES:
                a=[r for r in metric if (r["caso"],r["condicion"],r["canal"])==(c,g,ch)]
                n=sum(r["n"] for r in a)
                resumen.append(dict(caso=c,condicion=g,canal=ch,n=n,sesgo=sum(r["suma"] for r in a)/n,RMSE=np.sqrt(sum(r["suma2"] for r in a)/n),ancho=a[0]["ancho"],cobertura=sum(r["cubiertos"] for r in a)/n,fraccion_ancho_cumple=float(a[0]["ancho"]<=2),saturaciones=sum(r["sat"] for r in a)))
    escribir(out, "metricas.csv",resumen)
    conv=[]
    for phase,counts in [("desarrollo",[100,200,400,800]),("prueba",[200])]:
        for c in CASOS:
            for n in counts:
                a=[r for r in riesgos if r["fase"]==phase and r["caso"]==c][:n]
                prob=np.mean([r["exc"] for r in a])
                maxima=np.array([r["maxTp"] for r in a])
                boot=np.random.default_rng(98).choice(maxima,(500,n))
                rec=np.array([r["rec_min"] for r in a])
                conv.append(dict(fase=phase,caso=c,n=n,prob=prob,lim_sup_95_si_cero=1-.05**(1/n) if prob==0 else "",p95_max=np.percentile(maxima,95),se_p95=np.percentile(boot,95,axis=1).std(),seg_fuera_media=np.mean([r["seg_fuera"] for r in a]),rec_mediana_min=np.nanmedian(rec) if np.isfinite(rec).any() else "",rec_censuradas=np.isnan(rec).sum() if c==CASOS[3] else ""))
    escribir(out, "convergencia.csv",conv)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida", type=Path, default=Path(__file__).resolve().parent / "resultados",
        help="Carpeta de salida (por defecto: resultados junto al script).",
    )
    resultados = parser.parse_args().salida.resolve()
    final = resultados / "final"
    final.mkdir(parents=True, exist_ok=True)

    print("1/4  Verificación térmica", flush=True)
    ejecutar_paso_01(resultados)
    print("2/4  Termostato y apertura de puerta", flush=True)
    ejecutar_paso_02(resultados)
    print("3/4  Cadena de medición ideal", flush=True)
    verificar_cadena_ideal(final)
    print("4/4  Calibración, validación y Monte Carlo", flush=True)
    ejecutar_experimentos(final)
    print(f"Resultados generados en: {resultados}", flush=True)


if __name__ == "__main__":
    main()
