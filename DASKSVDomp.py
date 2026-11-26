import numpy as np
import torch as tc
from torch.nn import functional as F
import torch
from ompingpu import *

# Version 4 del algoritmo DASKSVD, con modificacion para robustecer la actualización de átomos.

def update_dictionary_approx_3(D, Y, X):
    """versión 4: KSVD aproximado, con reemplazo de átomos degenerados
    y actualización de coeficientes restaurada."""

    n_atoms = D.size(1)

    for k in range(n_atoms):
        indices = tc.abs(X[k, :]) >= 1e-10
        if indices.sum() == 0:
            continue

        g = X[k, indices]

        if tc.any(tc.isnan(g)) or tc.any(tc.isinf(g)):
            print(f"[k={k}] g ya viene corrupto (NaN/Inf) antes del update; se omite")
            continue

        d_old = D[:, k].clone()   # por si hay que revertir
        D[:, k] = 0               # excluir la contribución propia de este átomo

        # d = E_k @ g, sin materializar E_k completo
        d = Y[:, indices] @ g.T - tc.matmul(D, (X[:, indices] @ g.T))

        if tc.any(tc.isnan(d)) or tc.any(tc.isinf(d)):
            print(f"[k={k}] d corrupto al calcularlo; se revierte y se omite")
            D[:, k] = d_old
            continue

        d_norm = tc.norm(d)

        if d_norm < 1e-8:
            # átomo degenerado: D[:, k] sigue en cero acá
            residual = Y - tc.matmul(D, X)
            res_norms = tc.norm(residual, dim=0)
            sig_norms = tc.norm(Y, dim=0)
            valid = sig_norms > 1e-8

            if valid.any():
                res_norms_masked = res_norms.clone()
                res_norms_masked[~valid] = -1.0
                peor = tc.argmax(res_norms_masked)
                d = Y[:, peor] / sig_norms[peor]
            else:
                d = tc.randn(D.size(0), dtype=D.dtype, device=D.device)
                d = d / tc.norm(d)

            D[:, k] = d
            X[k, :] = 0            # este átomo arranca "limpio", sin soporte
            continue

        d = d / d_norm

        # recalcular coeficientes ANTES de pisar D[:, k], usando D con la
        # columna k todavía en cero (si no, el átomo nuevo se contaría a sí mismo)
        dD = tc.matmul(d, D)
        new_g = tc.matmul(d, Y[:, indices]) - tc.matmul(dD, X[:, indices])

        if tc.any(tc.isnan(d)) or tc.any(tc.isinf(d)) or \
           tc.any(tc.isnan(new_g)) or tc.any(tc.isinf(new_g)):
            print(f"[k={k}] NaN/Inf tras recalcular coeficientes; se revierte y se omite")
            D[:, k] = d_old
            continue

        if new_g.abs().max() > 1e5:
            print(f"[k={k}] coeficientes grandes ({new_g.abs().max().item():.3e}), revisar")

        D[:, k] = d
        X[k, indices] = new_g

    return D, X


def KSVD_gpu(Y, n_atoms, sparsity_level, n_iter, verbose=True, **kwargs):
    """
    K-SVD algorithm
    Y: data to encode (n_features, n_samples)
    n_atoms: number of atoms in the dictionary
    sparsity_level: maximum number of non-zero coefficients
    n_iter: number of iterations
    """

    omp_batch_size = kwargs.get("omp_batch_size", 2000)
    
    n_features = Y.size(0)
    D = F.normalize(tc.randn(n_features, n_atoms, device=Y.device), p=2, dim=0)    
    k = int(sparsity_level*D.size(1))
    Ycpu = np.asfortranarray(np.double(Y.to("cpu").numpy()))

    for j in range(n_iter):
        DTD = torch.matmul(D.T,D)      
        X = omp_batch(D, Y, XTX=DTD, n_nonzero_coefs=k,tol=1e-8,batch_size=omp_batch_size).T  
        if tc.any(tc.isinf(X)):
            print("Error en la matriz X")

        if((D==0).sum()>0):
            print((D==0).sum())

        
        D_old = D.clone()
        D, X = update_dictionary_approx_3(D, Y, X)
        if torch.any(torch.isnan(D)):
            print("Error en la matriz D")
        converg = tc.norm(D - D_old)
        if verbose:
            print("Iteracion KSVD: ",j, "Diferencia en Diccionario: ",converg, " Error de reconstruc: ", tc.norm(Y - D @ X))    # Parametro convergencia de D, o modificacion del diccionario
        if converg < 1e-6:
            break
        if torch.any(torch.isnan(D)):
            print("Error en la matriz D")
    print("\n")
    return D, X



class DASKsvd2:
    '''
    X : Datos de entrada para entrenamiento, dispuesto en forma de "samples x features"
        Ej: 200 señales de 128 muestras de longitud (200x128)
    
    Y : Labels, Targets o clases de los datos en X, vector o lista de cantidad igual a los samples
        Ej: vector o lista de 200 elementos correspondinte a las 200 señales (unidimensional)
    
    p_percent: porcentaje de elementos por clase utilizados para el entrenamiento en cada iteracion
                el porcentaje da un valor en relacion a la clase de menos frecuente

    sparsity : proporcion de "sparsidad" de las representaciones optenidas, es decir componentes no nulos
            debe estar entre  0 < q < 1    
    
    redundance : define la cantidad de atomos del diccionario en funcion a la longitud de las señales
        Ej: Si se define un factor de redundancia de 2 y la señal 128 features, el diccionario tendrá     
        un tamaño de 256 atomos X 128

    ItDas : Cantidad de iteraciones del DAS-Ksvd, en funcion de la cantidad de iteraciones genera un diccionario con "ItDAS" atomos por clase
        Si son 3 clases el atomo (ItDas X clase)
    
    ItKsvd : Iteraciones del metodo Ksvd
    
    pdescuento : disminucion de la distribucion de probabilidad para los samples seleccionados en las iteraciones del DAS
    
    addnoice : Ruido adicionado a los datos para generalizar, se adiciona en cada iteracion del DAS
    
    discMeasureParams : Define los coeficientes que acompañan al metodo de discriminacion de atomos
     deben ser pares de valores cuya suma sea <=1. Ej: [0.8, 0.1] o matrices [ [1, 0] [0.1, 0.5] [0.8, 0.2] ]
     Para mas detalle analizar los metodos de discriminacion MDAS y MDCS

    Las funciones de torch y numpy se utilizan segun el flag torchuse al inicializar
    '''
    def __init__(self, X, Y,p_percent ,sparsity,redundance,ItDas = 20, ItKsvd=15,pdescuento=0.5,addnoice=0.1 ,discMeasureParams = [1,0],device='cpu'):
        self.X = X
        self.targets = Y
        self.ntargets = None 
        self.q = sparsity
        self.r = redundance

        self.DiscCoeficient = discMeasureParams

        self.beta = pdescuento          # porcentaje de descuento de la distribucion de probabilidad
        self.desvnoice = addnoice       # Desviacion de ruido agregada a la señal

        self.Itdas = ItDas
        self.ItKsvd = ItKsvd

        self.probdiscont = pdescuento
        self.noicecoef = addnoice

        self.D_Phi = None
        
        self.ntargets,self.countclass = tc.unique(self.targets, return_counts=True)
         
        self.ndataxit = int(tc.floor(tc.min(self.countclass)* p_percent)) 
        self.natoms = int(self.r * X.shape[1])

        self.device = device

        self.history_train = []
        return
    



    def fit(self,discriminadores=[1,0], **kwargs):

        omp_batch_size = kwargs.get("omp_batch_size", 2000)

        elems, m = self.X.shape
        probabilitydist = tc.ones(elems,device=self.device) / elems

        numgrilla = len(discriminadores)
        print("\n")

        if numgrilla<2:
            DPhi = tc.zeros((1,m,self.Itdas*self.ntargets.size()[0]),device=self.device)
        else:
            DPhi = tc.zeros((numgrilla,m,self.Itdas*self.ntargets.size()[0]),device=self.device)
        
        for itdas in range(self.Itdas):
            print(" - Iteracion DAS-KSVD "+ str(itdas) +"/"+str(self.Itdas))
            indices, probabilitydist = self.selecciondatos(probabilitydist)     # Test de cantidad para cada clase: (self.targets[indices]==0).sum(),(self.targets[indices]==1).sum(),(self.targets[indices]==2).sum()
            
            # Aprendizaje por Ksvd
            #self.dlmethod.fit(self.X[indices]) 
            #Phi = self.dlmethod.components_
            #gamma = self.ompmethod( self.X[indices],Phi ,n_nonzero_coefs=ceil(self.natoms*self.q) )
            Phi, gamma = KSVD_gpu(self.X[indices].T, self.natoms, self.q, self.ItKsvd,omp_batch_size=omp_batch_size)
            #KSVD_gpu(Y, n_atoms, sparsity_level, n_iter)



            # Algoritmo de discriminacion
            [coefDisc, bestclass, secondclass] = self.DiscAtoms(self.X[indices],gamma,Phi,self.targets[indices],discriminadores)
            ##coefDisc[np.isnan(coefDisc)] = 0 ##### INCORPORADO en 2024 y eliminado al pasar a torch, generaria nuevamente problemas
            coefDisc[tc.isnan(coefDisc)] = 0
            # Extraccion del atomo por clase
            bestclass = tc.Tensor(bestclass).to(self.device)
            for gridit in range(numgrilla):
                for itcl,namecl in enumerate(self.ntargets):
                    #Seleccion de atomos por clase
                    seleccion = (bestclass==itcl)
                    item =  (coefDisc[gridit]*seleccion).argmax()
                    DPhi[gridit,:,itcl*self.Itdas+itdas] = Phi[:,item]    # Atomos ordenados en columnas
        print("\n")
        self.D_Phi = DPhi
        return DPhi



    def selecciondatos(self,probin):
            # Retorna 2 vectores, el primero de los indices para los datos
            # y el segundo con la distribucion de probabilidad reducida en el factor dado
            # para la seleccion
            probout = probin.clone()
            numbers = tc.arange(probin.size(0),device=self.device)
            ncl = self.ntargets.size(0)
            selected = tc.zeros(self.ndataxit * ncl,dtype=tc.int32 ,device=self.device)
            for i in range(ncl):
                indices_interclase = numbers[self.targets==self.ntargets[i]]
                sub_indices_selected = tc.multinomial(probin[self.targets==self.ntargets[i]]/probin[self.targets==self.ntargets[i]].sum(), self.ndataxit, replacement=False)
                selected[i * self.ndataxit: (i+1)*self.ndataxit] = indices_interclase[sub_indices_selected]
                #selected[i * self.ndataxit: (i+1)*self.ndataxit] = np.random.choice(numbers[self.targets==self.ntargets[i]],self.ndataxit,False,p=probin[self.targets==self.ntargets[i]]/probin[self.targets==self.ntargets[i]].sum())
            probout[selected] = probin[selected] * self.probdiscont
            return selected, probout 
    




    def DiscAtoms(self,datos,represent,dicc,labels,parametros):
        clases = self.ntargets  # Cantidad de clases 
        ncl = clases.shape[0]

        priorclass = []
        secondclass= []
        represent = represent.T
        dicc = dicc.T

        errorinclass = []
         
        for itcl in range(ncl):
            segment = labels == self.ntargets[itcl]
            errorinclass.append( datos[segment] - represent[segment] @ dicc )
        ###
        # -- Frecuencia de activacion
        ###      
        m_af = tc.zeros(dicc.shape[0],device=self.device)
        for atm in range(dicc.shape[0]):
            probs = []
            for itcl in range(ncl):
                indsubset = (labels == clases[itcl])
                subset = represent[indsubset,atm]
                probs.append( (subset!=0).sum() / indsubset.sum() )
            probs = tc.Tensor(probs)
            [c1, c2] = tc.argsort(probs,descending=True)[:2]
            priorclass.append(c1.item())
            secondclass.append(c2.item())
            m_af[atm] = (probs[c1]-probs[c2])/probs[c1]
        m_cm = tc.zeros(dicc.shape[0],device=self.device)
        m_re = tc.zeros(dicc.shape[0],device=self.device)
        for atm in range(dicc.shape[0]):
            ind1 = self.ntargets[priorclass[atm]]==labels 
            ind2 = self.ntargets[secondclass[atm]]==labels 
            nind1 = tc.Tensor(ind1).sum()
            nind2 = tc.Tensor(ind2).sum()
            ###
            # -- Magnitud de coeficiente
            ###
            auxcoefprior = tc.sum(tc.abs( represent[ind1,atm]))/nind1
            auxcoefsecond= tc.sum(tc.abs( represent[ind2,atm]))/nind2
            if auxcoefprior > auxcoefsecond:
                m_cm[atm] = (auxcoefprior-auxcoefsecond)/auxcoefprior
            ###
            # -- Error de representacion
            ###
            auxerrprior = tc.linalg.norm(errorinclass[priorclass[atm]]+ tc.matmul(represent[ind1, atm].reshape(-1, 1), dicc[atm].reshape(1, -1)),'fro').sum() / nind1 
            auxerrsecon = tc.linalg.norm(errorinclass[secondclass[atm]]+ tc.matmul(represent[ind2,atm].reshape(-1,1),dicc[atm].reshape(1,-1)),'fro').sum()/ nind2
            if auxerrprior > auxerrsecon:
                m_re[atm] = (auxerrprior-auxerrsecon)/auxerrprior
        comp = tc.zeros((len(parametros),dicc.size(0)),device=self.device)
        for num_p, param in enumerate(parametros):
            comp[num_p] = param[0]*m_af + param[1]*m_cm + (param[0]-param[1])*m_re
        return comp, priorclass, secondclass
      