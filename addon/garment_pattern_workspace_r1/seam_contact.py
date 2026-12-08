"""Transfer external contact motion across closed sewing stations on the material mesh."""
from collections import defaultdict

import numpy as np


def _components(rows):
    owners = {}
    def root(i):
        while i != owners[i]:
            owners[i] = owners[owners[i]]
            i = owners[i]
        return i
    for row in rows:
        key = next(iter(row))
        for vertex in row:
            owners.setdefault(vertex, vertex)
            owners[root(vertex)] = root(key)
    return {i: root(i) for i in owners}


def _independent_links(rows):
    # A coincident pair of original vertices also equates their linear interpolants.
    # Removing those redundant rows keeps separate point pairs local on matching grids.
    exact = [row for row in rows if len(row)==2 and abs(sum(row.values()))<1e-12]
    joined = _components(exact)
    for row in rows:
        if len(row)>2:
            combined = defaultdict(float)
            for node, value in row.items():
                combined[joined.get(node,node)] += value
            if all(abs(value)<1e-12 for value in combined.values()):
                continue
        yield row


def _mobility(rows, scale):
    """Mass-weighted nullspace response for sewing and barycentric pin equalities."""
    if not rows:
        return np.diag(scale*scale)
    a = np.zeros((len(rows),len(scale)))
    for i,row in enumerate(rows):
        for j,weight in row.items():
            a[i,j] = weight*scale[j]
    _,s,v = np.linalg.svd(a,full_matrices=False)
    basis = v[s>s[0]*1e-10]
    return (np.eye(len(scale))-basis.T@basis)*scale[:,None]*scale


def _contact_limits(motion, mobility, slots, normal, length, inverse):
    """Enforce each incident contact's requested displacement along its own normal."""
    gap = length-np.einsum('ij,ij->i',motion[slots],normal)
    tol = max(1e-12, float(length.max())*1e-8)
    active = np.flatnonzero(gap>tol)
    if not len(active):return motion,True
    # Sewing and pins can remove every degree of freedom at a loaded node.
    # The projected diagonal can then consist only of SVD roundoff. Solving
    # that tiny system at its own scale would invent finite pin motion.
    diagonal = mobility[slots,slots]
    immobile = diagonal <= 64 * np.finfo(float).eps * inverse[slots]
    if np.any(immobile[active]):
        return motion,False
    if len(slots)==1:
        i=slots[0];diagonal=mobility[i,i]
        if diagonal<=1e-14:return motion,False
        extra=(mobility[:,i]*(gap[0]/diagonal))[:,None]*normal[0]
        if np.max(np.abs(extra))>8.*length[0]:return motion,False
        return motion+extra,True
    gram = mobility[np.ix_(slots,slots)]*(normal@normal.T)
    for _ in range(2*len(slots)+2):
        if not len(active):break
        gram_a = gram[np.ix_(active,active)]
        multiplier = np.linalg.lstsq(gram_a,gap[active],rcond=1e-10)[0]
        bad = int(np.argmin(multiplier))
        if multiplier[bad]<-tol:
            active = np.delete(active,bad)
            continue
        extra = mobility[:,slots[active]]@(np.maximum(multiplier,0.)[:,None]*normal[active])
        needed = gap - np.einsum('ij,ij->i',extra[slots],normal)
        k = int(np.argmax(needed))
        if needed[k]<=tol and np.max(np.abs(extra))<=8.*float(length.max()):
            return motion+extra,True
        if k in active:break
        active = np.append(active,k)
    return motion,False


class _Region:
    def __init__(self, nodes, sewing, pins, inverse):
        self.nodes = np.array(sorted(nodes),dtype=np.intp)
        local = {int(v):i for i,v in enumerate(self.nodes)}
        self.rows = [{local[k]:v for k,v in row.items()} for row in sewing]
        self.pins = [{local[k]:v for k,v in row.items()} for row in pins]
        self.inv = inverse[self.nodes]
        self.mobility = None
        if len(self.nodes)<=96:
            self.mobility = _mobility(self.rows+self.pins,np.sqrt(self.inv))
        else:
            occupied=[];colors=[]
            for row in self.rows+self.pins:
                for taken,batch in zip(occupied,colors):
                    if taken.isdisjoint(row):break
                else:
                    taken=set();batch=[];occupied.append(taken);colors.append(batch)
                taken.update(row);batch.append(row)
            self.sweeps=[]
            for batch in colors:
                width=max(map(len,batch))
                ids=np.zeros((len(batch),width),dtype=np.intp)
                coeff=np.zeros(ids.shape)
                for i,row in enumerate(batch):
                    ids[i,:len(row)]=list(row);coeff[i,:len(row)]=list(row.values())
                mass=self.inv[ids]*coeff
                total=np.sum(mass*coeff,axis=1,keepdims=True)
                response=np.divide(mass,total,out=np.zeros_like(mass),where=total>1e-20)
                self.sweeps.append((ids,coeff,response))

    def _sparse(self, motion, slots, normal, length):
        # Long chains with unequal edge spacing have overlapping rows. Sparse sweeps
        # move only connected supports reached by this contact; storage stays linear.
        for _ in range(24):
            peak = 0.
            for ids,coeff,response in self.sweeps:
                gap=np.einsum('ij,ijk->ik',coeff,motion[ids])
                peak=max(peak,float(np.max(np.abs(gap))))
                np.add.at(motion,ids,-response[:,:,None]*gap[:,None,:])
            short = np.maximum(0.,length-np.einsum('ij,ij->i',motion[slots],normal))
            motion[slots] += short[:,None]*normal
            if max(peak,float(short.max()))<1e-10:break
        return motion

    def apply(self, slots, shifts):
        local = np.searchsorted(self.nodes,slots)
        motion = np.zeros((len(self.nodes),3))
        motion[local] = shifts
        length = np.linalg.norm(shifts,axis=1)
        moving = (length>1e-14)&(self.inv[local]>0)
        motion[self.inv<=0] = 0.
        if not moving.any():return motion
        local,length = local[moving],length[moving]
        normal = shifts[moving]/length[:,None]
        if self.mobility is not None:
            load = np.divide(motion,self.inv[:,None],out=np.zeros_like(motion),where=self.inv[:,None]>0)
            joint = self.mobility@load
            solved,ok = _contact_limits(joint,self.mobility,local,normal,length,self.inv)
            if ok:return solved
            # Opposing contact normals or a fixed opposite bank can make locking
            # the seam impossible. Keep the external contact, subject to hard pins.
            missing=np.maximum(0.,length-np.einsum('ij,ij->i',joint[local],normal))
            motion=joint
            motion[local] += missing[:,None]*normal
        else:
            motion = self._sparse(motion,local,normal,length)
        if self.pins:
            pin_nodes=np.array(sorted({i for row in self.pins for i in row}))
            # Pin supports outside the contact keep barycentric pins exact. Separate
            # pin clusters avoid forming a dense matrix for a whole long seam.
            ids=_components(self.pins)
            for cluster in set(ids.values()):
                nodes=pin_nodes[[ids[i]==cluster for i in pin_nodes]]
                pmap={int(v):i for i,v in enumerate(nodes)}
                rows=[{pmap[k]:v for k,v in row.items()} for row in self.pins if next(iter(row)) in pmap]
                inv=self.inv[nodes];mobility=_mobility(rows,np.sqrt(inv))
                load=np.divide(motion[nodes],inv[:,None],out=np.zeros_like(motion[nodes]),where=inv[:,None]>0)
                pinned=mobility@load
                hits=[i for i,v in enumerate(local) if v in pmap]
                if hits:
                    slots=np.array([pmap[local[i]] for i in hits],dtype=np.intp)
                    fixed,ok=_contact_limits(pinned,mobility,slots,normal[hits],length[hits],inv)
                    if ok:pinned=fixed
                motion[nodes]=pinned
        return motion


class SeamContact:
    def __init__(self,blocks):
        self.blocks=tuple(blocks)
        self.rows=[{int(block.nodes[j]):float(row[j]) for j in np.flatnonzero(row)}
                   for block in self.blocks for row in block.jac]
        self.mask=None
        self.pin_rows=None
        self.inverse=None
        self.regions={}

    def prepare(self,x,thread_lengths,inverse,pins):
        if not self.blocks:return
        mask=np.concatenate([(np.asarray(lengths)<=.00025)&(block.distances(x)<=.001)
                             for block,lengths in zip(self.blocks,thread_lengths,strict=True)])
        pin_rows=pins.rows if pins is not None else None
        if self.inverse is inverse and self.pin_rows is pin_rows and np.array_equal(mask,self.mask):return
        self.mask,self.inverse,self.pin_rows=mask,inverse,pin_rows
        self.regions.clear()
        sewn=list(_independent_links([self.rows[i] for i in np.flatnonzero(mask)]))
        if not sewn:return
        anchors=list(pin_rows.values()) if pin_rows else []
        components=_components([*sewn,*anchors])
        stitch_groups,pin_groups=defaultdict(list),defaultdict(list)
        for row in sewn:stitch_groups[components[next(iter(row))]].append(row)
        for row in anchors:pin_groups[components[next(iter(row))]].append(row)
        for key,rows in stitch_groups.items():
            fixed=pin_groups[key]
            nodes={n for row in (*rows,*fixed) for n in row}
            region=_Region(nodes,rows,fixed,np.asarray(inverse))
            for node in nodes:self.regions[node]=region

    def distribute(self,slots,shifts):
        """Return unique global nodes and displacements. Inputs are never modified."""
        if not self.regions or not len(slots):return slots,shifts
        slots=np.asarray(slots,dtype=np.intp);shifts=np.asarray(shifts,dtype=float)
        touched=defaultdict(list)
        for i,node in enumerate(slots):
            region=self.regions.get(node)
            if region is not None:touched[region].append(i)
        if not touched:return slots,shifts
        direct=np.ones(len(slots),dtype=bool)
        added,values=[],[]
        for region,idx in touched.items():
            direct[idx]=False
            motion=region.apply(slots[idx],shifts[idx])
            used=np.any(motion!=0.,axis=1)
            added.append(region.nodes[used]);values.append(motion[used])
        return np.concatenate([slots[direct],*added]),np.concatenate([shifts[direct],*values])
