"""Document-transcribed fixed prior and read-only native direction audit."""
import numpy as np
from scipy.spatial.transform import Rotation

from src.motion_reconstruction.tum_native.model import forward
from src.motion_reconstruction.tum_native.schema import canonical_hash

GOLD_MM=np.array([
    [45.426771,-22.194128,53.949136,12.334756,0,0,0,0],
    [-11.349076,0,.141390,9.767508,0,0,0,0],
    [0,0,0,0,13.204,11.2147,-12.57515,-8.5156],
    [0,0,0,0,10.1898,-19.6193,14.2633,-24.0633]],dtype=float)


def reference_matrix():
    def eq2(c,x,y):
        return np.dot(c,[1,x,y,x*y,x*x,y*y,x*x*y,x*y*y,x*x*y*y,x**3,y**3,x**3*y,x*y**3,x**3*y*y,x*x*y**3,x**3*y**3])
    def eq3(c,x,y):
        return np.dot(c,[1,x,y,x*y,x*x,y*y,x*x*y,x*y*y,x*x*y*y,x**3,x**3*y,x**3*y*y,x**4,x**4*y,x**4*y*y,x**5,x**5*y,x**5*y*y])
    q=np.pi/2
    bic=[8.4533,36.6147,2.4777,-19.432,2.0571,0,13.6502,0,0,-5.6172,0,-2.0854,0,0,0,0]
    bic_ps=[1.7271,-4.1504,5.3103,-8.197,.4405,1.0401,2.6866,-5.5137,.6448,0,-1.0155,0,2.9534,0,-.5583,0]
    brd=[15.2564,-11.8355,2.8129,-5.7781,44.8143,0,2.9032,0,0,-13.4956,0,-.394,0,0,0,0]
    brd_ps=[3.8748,-3.1232,-2.3556,6.0596,7.9944,.0973,-2.9923,-2.0882,-3.9195,-2.221,-.1293,.4969,.3683,1.3385,.9909,-.3279]
    pro=[11.0405,-1.0079,.3933,-10.4824,-12.1639,-.4369,36.9174,3.5232,-10.4223,21.2604,-37.2444,10.2666,-11.006,14.5974,-3.9919,1.7526,-2.0089,.546]
    pro_ps=[5.0238,7.6939,-.2566,.9826,-3.3182,0,-.3034,0,0,0,0,0,0,0,0,0]
    matrix=GOLD_MM.copy()
    matrix[:2,:4]=[[eq2(bic,q,q),sum(c*q**i for i,c in enumerate([-24.5454,-8.8691,9.3509,-1.7518,0])),eq2(brd,q,q),eq3(pro,q,q)],
                       [eq2(bic_ps,q,q),0,eq2(brd_ps,q,q),eq2(pro_ps,q,q)]]
    if np.max(abs(matrix-GOLD_MM))>=1e-3:raise ValueError('Document polynomial/golden matrix mismatch')
    return matrix


def audit_directions(model):
    """Geometric right-arm convention, not independent anatomical validation."""
    eps=1e-5;states=np.zeros((5,10));states[1:,3:7]=np.eye(4)*eps
    _,_,rotations,_,joints=forward(model,states,np.repeat(np.eye(3)[None],5,axis=0),np.zeros((5,3)))
    upper=joints[:,1]-joints[:,0];lower=joints[:,2]-joints[:,1]
    unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
    flexion=np.arccos(np.clip(np.sum(unit(upper)*unit(lower),axis=1),-1,1))
    distal=unit(lower[0]);local=model['segments']['forearm']['local_m']
    radial=rotations[0,2]@(np.array(local['m_rp'])-np.array(local['m_up']))
    radial=unit(radial-distal*np.dot(radial,distal))
    palmar=-unit(np.cross(distal,radial))
    hand=np.einsum('nij,j->ni',rotations[:,3],model['hand_tip_M_m'])
    twist=Rotation.from_matrix(rotations[2,2]@rotations[0,2].T).as_rotvec()/eps
    derivatives=np.array([(flexion[1]-flexion[0])/eps,
        np.dot(twist,-distal),np.dot((hand[3]-hand[0])/eps,palmar),np.dot((hand[4]-hand[0])/eps,radial)])
    if np.any(abs(derivatives)<1e-3):raise ValueError('Degenerate native direction audit')
    signs=np.sign(derivatives).astype(int)
    return dict(signs=signs.tolist(),derivatives=derivatives.tolist(),native_model_hash=canonical_hash(model),
        evidence=['increase of upper/forearm bend angle','rotation projected on proximal forearm axis (right-arm pronation convention)',
                  'hand-tip displacement toward geometric palmar direction','hand-tip displacement toward radius marker'],
        reference_anatomical_zero=model['reference']['anatomical_zero'],technical_directions_verified=True,
        anatomical_equivalence_verified=False,forearm_interpretation='technical-coordinate empirical prior',
        original_ramsay_pdf_verified=False,prior_source='user-provided implementation document appendix A',
        mixed_channels=['FCR/PL channel represented by FCR prior','ECR represented by ECRL/ECRB average'])


def fixed_prior(model,expected_signs):
    audit=audit_directions(model)
    if audit['signs']!=expected_signs:raise ValueError(f'Native signs differ: {audit["signs"]}')
    matrix=np.diag(expected_signs)@reference_matrix()/30.
    audit.update(reference_mm=reference_matrix().tolist(),matrix=matrix.tolist(),matrix_hash=canonical_hash(matrix.tolist()))
    return matrix,audit
