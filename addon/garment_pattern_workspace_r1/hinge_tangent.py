"""Include the measured derivative of the rotating hinge normal in the positive tangent stiffness."""
import numpy as np
from . import numeric as sparse
from .cloth_cut import SweptMaterialDynamic
from .dynamic_conservative import unit,pull_unit,dot

class HingeTangentDynamic(SweptMaterialDynamic):
    def skin_rows(self,x):
        matrices=[]
        diagnostics=[]
        for sheet,w in zip(self.sol.materials,self.weights):
            local=x[sheet.segment];indices=sheet.hinges
            if not len(indices):
                # A triangular patch, or one bounded entirely by pressed folds,
                # still has membrane degrees of freedom in the global system.
                size = 3 * sheet.count
                matrices.append(sparse.Matrix([], [], [], (size, size)))
                continue
            a,b,c,d=local[indices].transpose(1,0,2)
            edge=b-a;left=c-a;right=d-a
            l=np.cross(edge,left);r=np.cross(right,edge)
            lh,la=unit(l);rh,ra=unit(r);n,length=unit(lh+rh)
            fallback=length<=1e-8;n[fallback]=lh[fallback]
            coeff=sheet.coefficients[4*sheet.triangle_count:]
            bend=np.einsum('ij,ijk->ik',coeff,local[indices])
            # The old tangent already bounds the derivative of jump·n with n held constant.
            gl=pull_unit(lh+rh,bend);gr=gl.copy()
            gl[fallback]=bend[fallback];gr[fallback]=0.
            gl=pull_unit(l,gl);gr=pull_unit(r,gr)
            gb=np.cross(left,gl)+np.cross(gr,right);gc=np.cross(gl,edge);gd=np.cross(edge,gr)
            jac=np.stack((-gb-gc-gd,gb,gc,gd),axis=1)
            curvature=dot(bend,n)-sheet.rest_bend
            weight=w[4*sheet.triangle_count:]
            size=np.linalg.norm(jac.reshape(len(jac),-1),axis=1)
            peak=int(np.argmax(size))
            diagnostics.append(dict(vertices=(indices[peak]+sheet.segment.start).tolist(),
                max_normal_derivative=float(size[peak]),normal_sum_length=float(length[peak]),
                rest_angle_deficit_deg=float(180.-np.rad2deg(np.arccos(np.clip(lh[peak]@rh[peak],-1.,1.)))),
                current_curvature=float(curvature[peak]),min_twice_area_m2=float(min(la[peak],ra[peak]))))
            jac*=np.sqrt(weight)[:,None,None]
            cols=(indices[:,:,None]*3+np.arange(3)).reshape(len(indices),12)
            rows=np.broadcast_to(np.arange(len(indices))[:,None],cols.shape)
            J=sparse.csr_matrix((jac.ravel(),(rows.ravel(),cols.ravel())),shape=(len(indices),3*sheet.count))
            matrices.append(sparse.normal(J,np.ones(J.shape[0])))
        self.bend_tangent=sparse.block_diag(matrices,format='csc');self.hinge_diagnostics=diagnostics
        return super().skin_rows(x)
