"""Authored educational content per model class. These texts are static reference material that is
attached AFTER the model has produced a finding; they are not model output."""

DISCLAIMER = ("This report is generated using AI-based image analysis and is intended for screening and "
              "educational assistance only. It is not a confirmed medical diagnosis and must not replace "
              "examination by a qualified ENT specialist.")

ALL_CONDITIONS = [
    "Acute otitis media", "Chronic otitis media", "Otitis externa (swimmer's ear)", "Otomycosis (fungal ear infection)",
    "Myringitis", "Bullous myringitis", "Chronic suppurative otitis media", "Eustachian tube dysfunction",
    "Tympanic membrane perforation", "Retracted tympanic membrane", "Tympanosclerosis", "Eardrum scarring",
    "Atelectasis of the tympanic membrane", "Cholesteatoma", "Cerumen impaction", "Foreign body in the ear canal",
    "Ear canal stenosis", "Ear canal eczema or dermatitis", "Granulation tissue", "Ear canal polyps",
    "Middle-ear effusion", "Hemotympanum", "Normal tympanic membrane",
]

# Conditions the shipped model was trained to recognise (others are NOT assessed).
MODEL_SCOPE = {
    "Acute Otitis Media": "Acute otitis media",
    "Cerumen Impaction": "Cerumen impaction",
    "Chronic Otitis Media": "Chronic otitis media",
    "Myringosclerosis": "Tympanosclerosis",
    "Normal": "Normal tympanic membrane",
}
NOT_ASSESSED = [c for c in ALL_CONDITIONS if c not in MODEL_SCOPE.values()]

KB = {
    "Acute Otitis Media": {
        "display": "Acute otitis media (features suggestive)",
        "region": "Tympanic membrane (eardrum) and middle ear",
        "clinical": "Appearance is consistent with acute otitis media: erythematous tympanic membrane with possible loss of normal "
                    "landmarks and possible middle-ear effusion. Bulging, otorrhoea or perforation cannot be judged reliably from one still image.",
        "plain": "The eardrum looks red and inflamed. This pattern is often seen with a middle-ear infection.",
        "causes": "Viral or bacterial infection, commonly following a cold or other upper-respiratory infection; Eustachian tube "
                  "dysfunction. More frequent in young children.",
        "steps": ["Have a doctor examine the ear (pneumatic otoscopy) to confirm; treatment decisions, including whether antibiotics are needed, are clinical.",
                  "Follow the doctor's advice on pain relief; do not put drops or objects in the ear unless prescribed.",
                  "Re-examine if symptoms persist beyond 48-72 hours."],
        "ent": "Clinical review within 24-48 hours is advisable. ENT referral if episodes are recurrent, effusion persists, or hearing is affected.",
        "ent_level": "soon",
        "urgent": "Seek urgent care for high fever, severe pain, ear discharge, swelling or redness behind the ear, facial weakness, "
                  "dizziness, stiff neck, or any infant under 6 months with ear symptoms.",
    },
    "Cerumen Impaction": {
        "display": "Cerumen (earwax) impaction",
        "region": "External auditory canal",
        "clinical": "Cerumen occupies the external auditory canal and limits or prevents visualisation of the tympanic membrane. "
                    "The eardrum itself cannot be assessed until the canal is cleared.",
        "plain": "Earwax is blocking the ear canal, so the eardrum cannot be seen properly.",
        "causes": "Narrow or hairy canals, cotton-swab or earbud/hearing-aid use pushing wax inward, or natural over-production.",
        "steps": ["Do not insert cotton swabs, pins or other objects.",
                  "Have a clinician remove the wax (irrigation, microsuction or curettage). Irrigation should be avoided if an eardrum hole or ear tubes may be present.",
                  "Re-image the ear after removal so the eardrum can be assessed."],
        "ent": "Routine review is usually sufficient; sooner if there is pain, discharge, sudden hearing loss or dizziness.",
        "ent_level": "routine",
        "urgent": "Seek prompt care for severe pain, discharge, dizziness or sudden hearing loss.",
    },
    "Chronic Otitis Media": {
        "display": "Chronic otitis media (features suggestive)",
        "region": "Tympanic membrane and middle ear",
        "clinical": "Appearance suggests chronic middle-ear disease (for example a possible perforation, mucosal changes, granulation or "
                    "debris). Cholesteatoma and perforation cannot be confirmed or excluded from a still image and need otomicroscopy and audiometry.",
        "plain": "The eardrum area looks changed in a way that can be seen with a long-standing ear problem.",
        "causes": "Recurrent or incompletely resolved middle-ear infection, persistent Eustachian tube dysfunction, or a non-healing eardrum perforation.",
        "steps": ["Arrange an ENT assessment with otomicroscopy and a hearing test (audiogram).",
                  "Keep the ear dry until assessed; avoid swimming and water entering the canal.",
                  "Do not use ear drops unless prescribed after an examination."],
        "ent": "ENT specialist evaluation is recommended.",
        "ent_level": "soon",
        "urgent": "Seek urgent care for ear discharge with pain, vertigo, facial weakness, or swelling behind the ear.",
    },
    "Myringosclerosis": {
        "display": "Myringosclerosis / tympanosclerosis (features suggestive)",
        "region": "Tympanic membrane (eardrum)",
        "clinical": "White, chalky plaques within the tympanic membrane are consistent with myringosclerosis (tympanosclerosis of the "
                    "membrane). Extent, middle-ear involvement and hearing impact require clinical and audiometric assessment.",
        "plain": "There are chalky white patches on the eardrum. These are usually old scars from past infections or ear tubes and are often harmless.",
        "causes": "Previous otitis media, ventilation tubes (grommets), or eardrum trauma.",
        "steps": ["Usually no treatment is needed if hearing is normal.",
                  "Consider a hearing test if there is hearing loss.",
                  "Mention it at routine ear check-ups so changes can be tracked."],
        "ent": "Routine review; not usually urgent.",
        "ent_level": "routine",
        "urgent": "Seek care if new pain, discharge or hearing change develops.",
    },
    "Normal": {
        "display": "No obvious abnormality detected",
        "region": "Tympanic membrane (eardrum)",
        "clinical": "No obvious abnormality was detected among the categories this model recognises. This does not exclude other ear conditions.",
        "plain": "No obvious problem was found in this image. This does not rule out ear disease.",
        "causes": "Not applicable.",
        "steps": ["If you have ear pain, hearing loss, discharge, ringing or dizziness, see a clinician regardless of this result.",
                  "Re-image if the picture was not clear or the whole eardrum was not in view."],
        "ent": "No ENT referral is indicated by this image alone; seek review if symptoms persist.",
        "ent_level": "none",
        "urgent": "",
    },
}

LIMITATIONS = [
    "The classifier recognises only five categories (acute otitis media, chronic otitis media, cerumen impaction, myringosclerosis, normal). "
    "Other conditions, including otitis externa, otomycosis, perforation, cholesteatoma, foreign bodies, polyps and hemotympanum, are NOT assessed.",
    "The model was trained on a single public research dataset of otoscope photographs and has not been clinically validated. "
    "Its model scores are the classifier's raw vote share on that dataset, not validated probabilities, and may not hold for other devices, lighting or patient populations.",
    "A single still image cannot show eardrum mobility, pain, hearing level or history, which are part of a clinical diagnosis.",
    "Severity is not graded because it cannot be supported from an image alone.",
]
