// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-  
#include <climits>
#include "routetable.h"
#include "network.h"
#include "queue.h"
#include "pipe.h"
#include "failuregenerator.h"
#include "switch.h"

// -- FibEntry
bool FibEntry::is_up() {
    Route* r = this->getEgressPort();
    if (!r || r->size() < 2) return false; // can't inspect safely

    Pipe* p = dynamic_cast<Pipe*>(r->at(1));
    if (!p) return false;

    auto it = FAILURE_GENERATOR->failingCables.find(p->getID());
    if (it == FAILURE_GENERATOR->failingCables.end()) return true;

    // link is down until recovery time
    return GLOBAL_TIME > it->second.second;
}

bool FibEntry::cp_reachable(uint32_t dst, int depth) {
    if (depth <= 0) return true;

    Route* r = getEgressPort();
    if (!r || r->size() < 3) return true;   // no next hop object -> don't filter

    // local hop must be up as a prerequisite
    if (!const_cast<FibEntry*>(this)->is_up()) return false;

    Switch* next = dynamic_cast<Switch*>(r->at(2));
    if (!next) return true;                 // next hop isn't a switch -> don't filter

    auto* nh = next->get_fib()->getRoutes((int)dst);
    if (!nh || nh->empty()) return false;

    // next hop is "reachable" if it has ANY continuation that's up (recursively)
    for (auto* fe : *nh) {
        if (!fe) continue;
        if (fe->is_up() && fe->cp_reachable(dst, depth - 1)) return true;
    }
    return false;
}

//-- RouteTable

void RouteTable::addRoute(int destination, Route* port, int cost, packet_direction direction){  
    if (_fib.find(destination) == _fib.end())
        _fib[destination] = new vector<FibEntry*>(); 
    
    assert(port!=NULL);

    _fib[destination]->push_back(new FibEntry(port,cost,direction));
}

void RouteTable::addHostRoute(int destination, Route* port, int flowid){  
    if (_hostfib.find(destination) == _hostfib.end())
        _hostfib[destination] = new unordered_map<int, HostFibEntry*>(); 
    
    assert(port!=NULL);

    (*_hostfib[destination])[flowid] = new HostFibEntry(port,flowid);
}


vector<FibEntry*>* RouteTable::getRoutes(int destination){
    if (_fib.find(destination) == _fib.end())
        return NULL;
    else        
        return _fib[destination];
}

HostFibEntry* RouteTable::getHostRoute(int destination,int flowid){
    if (_hostfib.find(destination) == _hostfib.end() ||
        _hostfib[destination]->find(flowid) == _hostfib[destination]->end())
        return NULL;
    else {
        return (*_hostfib[destination])[flowid];
    }
}

void RouteTable::setRoutes(int destination, vector<FibEntry*>* routes){
    _fib[destination] = routes;
}