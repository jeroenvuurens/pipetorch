with open('pipetorch/version.py') as fin:
    lines = fin.readlines()
with open('pipetorch/version.py', 'w') as fout:
    for l in lines:
        if l.startswith('__version__'):
            p = l.split('b')
            if len(p) > 1:
               l = p[0]
               nummers = l.split('.')
               nummers[-1] = nummers[-1].split('\'')[0]
               nummers[-1] = str(int(nummers[-1]) + 1)
               l = '.'.join(nummers) + 'a1' + '\''
            else:
               p = l.split('a')
               if len(p) > 1:
                  subnumber = int(p[1].split('\'')[0]) + 1
               else:
                  subnumber = 1
               l = p[0] + 'a' + str(subnumber) + '\''
        fout.write(l)
