import numpy as np

def conv(what, type, power=1):
    return what * convert[type]**(-power)

def clever_conv(what, original, using):
    former_unit = original.split(" ")
    former_with_exponent = [former_unit[i].split("^") for i in range(len(former_unit))]
    for l in former_with_exponent:
        if len(l) == 1:
            l.insert(1, "1")
    former_without_exponent = [former_with_exponent[i][0] for i in range(len(former_unit))]
    using_unit = using.split("->")[0]
    new_unit = using.split("->")[1]
    for i, name in enumerate(former_without_exponent):
        if name == using_unit:
            break
    index = i

    power = int(former_with_exponent[index][1])
    value = what[original]
    transformed = value * convert[using]**power
    # print("Replacing: ", using_unit, " by ", new_unit)
    new_unit = original.replace(using_unit, new_unit)
    # print(new_unit)
    what[new_unit] = transformed

    return what



const = {
"SI" : {
    "c" : {"m s^-1" : 299792458,
           "km s^-1" : 299792.458},
    "G" : {"m^3 kg^-1 s^-2" : 6.67430e-11}
},

"DM" : {
    "v0" : {"km s^-1" : 220},
    "rho0" : {"GeV cm^-3" : 0.3},
    "v_esc" : {"km s^-1" : 544}
},

"MW" : {
    "star density"          :   {"pc^-3":       1e3   },    # pc^-3
    "star radius parameter" :   {"pc"   :       200   },    # pc
    "galaxy_radius"         :   {"pc"   :       8.1e3 },  # pc
    "DM rho0"               :   {"GeV cm^-3":   0.51    },   # GeV cm^-3
    "DM scale parameter"    :   {"pc"   :       8.1e3   },  # pc
    "virial radius"         :   {"pc"   :       261.3e3 }, # pc
    "DM concentration"       :   {"-"    :       10      },      # for some reason
    "age"                   :   {"s"    :       13.6 * 1e9 * 365 * 24 * 60 * 60,
                                 "yr"   :       13.6 * 1e9 }
}
}

convert = {
    "pc->cm" : 3.086e18,
    "pc->km" : 3.086e13,
    "km->pc" : 1/3.086e13,
    "cm->pc" : 1/3.086e18,
    "yr->s"  : 365 * 24 * 60 * 60,
    "s->yr" : 1/(365 * 24 * 60 * 60),
    "GeV->kg" : 1.78266192e-27,
    "day->s" : 24*60*60,
    "m->km" : 1/1000,
    "M⊙->kg" :  1.989E30,
    "R⊙->km" : 1392700,
    "kg->M⊙" :  1/1.989E30,
    "km->R⊙" : 1/1392700,
}

sun = {"mass" : 1.9891e30,
       "radius": 7e5}

clever_conv(const["MW"]["DM rho0"], "GeV cm^-3", "cm->pc")
clever_conv(const["MW"]["DM rho0"], "GeV pc^-3", "GeV->kg")
clever_conv(const["SI"]["G"], "m^3 kg^-1 s^-2", "m->km")
clever_conv(const["SI"]["G"], "km^3 kg^-1 s^-2", "kg->M⊙")
clever_conv(const["SI"]["G"], 'km^3 M⊙^-1 s^-2', "km->R⊙")

G = const["SI"]["G"]["km^3 kg^-1 s^-2"]

results = {"subres": {}}

if False:
    import inflect
    p = inflect.engine()

    def sayit(number, unit = 0):
        if unit == 0:
            print(p.number_to_words(float(format(number, ".1"))))
        else:
            print(p.number_to_words(float(format(number, ".1"))), unit)

    def usayit(number, unit = "-"):
        print(p.number_to_words(float(format(number[unit], ".1"))), unit)